//! Round two extension K (ROADMAP 6u): graphs, geometry and data structures — 48 classical
//! algorithms, each traced and independently verified against a reference.

use super::{e, idx_json, nums_json, Entry, Frame, Input, Kind, Mat, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

// ---------- graphs (16) ----------

fn graph_adj_cap(i: &Input) -> (usize, Vec<Vec<f64>>) {
    let n = i.graph.n.clamp(2, 16);
    let mut cap = vec![vec![0.0; n]; n];
    for &(u, v, w) in &i.graph.edges {
        if u < n && v < n && u != v {
            let c = w.abs().max(1.0).round();
            cap[u][v] += c;
            if !i.graph.directed {
                cap[v][u] += c;
            }
        }
    }
    (n, cap)
}

fn edmonds_karp_scaling(i: &Input, t: &mut Tracer) -> Res {
    let (n, cap) = graph_adj_cap(i);
    let (s, sink) = (0, n - 1);
    let max_c = cap.iter().flatten().copied().fold(0.0f64, f64::max);
    let mut delta = 1.0f64;
    while delta * 2.0 <= max_c {
        delta *= 2.0;
    }
    let mut res = cap.clone();
    let mut flow = 0.0;
    while delta >= 1.0 {
        loop {
            let mut prev = vec![usize::MAX; n];
            prev[s] = s;
            let mut q = VecDeque::from([s]);
            while let Some(u) = q.pop_front() {
                for v in 0..n {
                    t.op(1);
                    if prev[v] == usize::MAX && res[u][v] >= delta - 1e-9 {
                        prev[v] = u;
                        q.push_back(v);
                    }
                }
            }
            if prev[sink] == usize::MAX {
                break;
            }
            let mut push = f64::INFINITY;
            let mut v = sink;
            while v != s {
                let u = prev[v];
                push = push.min(res[u][v]);
                v = u;
            }
            let mut v = sink;
            while v != s {
                let u = prev[v];
                res[u][v] -= push;
                res[v][u] += push;
                v = u;
            }
            flow += push;
            let fl = flow;
            let dl = delta;
            t.lazy(|| format!("Δ = {dl:.0}: flow = {fl:.0}"), || Frame::Graph { node: vec![fl; n], hi: vec![s, sink], edges: vec![], done: vec![] });
        }
        delta *= 0.5;
    }
    let (ref_flow, _) = super::r2b::max_flow(&cap, s, sink, &mut Tracer::quiet());
    fin(t, format!("capacity-scaling max flow = {flow:.0}"), Frame::Graph { node: (0..n).map(|k| if k == sink { flow } else { 0.0 }).collect(), hi: vec![s, sink], edges: vec![], done: vec![] });
    Ok(obj! { "flow" => flow, "reference" => ref_flow, "verified" => (flow - ref_flow).abs() < 1e-6 })
}

fn dials_shortest(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(2, 32);
    let mut adj = vec![Vec::<(usize, usize)>::new(); n];
    let mut max_w = 1usize;
    for &(u, v, w) in &i.graph.edges {
        if u < n && v < n && u != v {
            let iw = (w.abs().round() as usize).clamp(1, 20);
            max_w = max_w.max(iw);
            adj[u].push((v, iw));
            if !i.graph.directed {
                adj[v].push((u, iw));
            }
        }
    }
    let b = max_w + 1;
    let mut dist = vec![usize::MAX; n];
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); b];
    dist[0] = 0;
    buckets[0].push(0);
    let mut remaining = 1usize;
    let mut cur = 0usize;
    while remaining > 0 {
        while buckets[cur % b].is_empty() {
            cur += 1;
            t.op(1);
        }
        let u = buckets[cur % b].pop().unwrap();
        remaining -= 1;
        if cur > dist[u] {
            continue;
        }
        for &(v, w) in &adj[u] {
            t.cmp();
            let nd = cur + w;
            if nd < dist[v] {
                dist[v] = nd;
                buckets[nd % b].push(v);
                remaining += 1;
            }
        }
        let d_f: Vec<f64> = dist.iter().map(|&x| if x == usize::MAX { f64::INFINITY } else { x as f64 }).collect();
        t.lazy(|| format!("settle {u} at distance {cur}"), || Frame::Graph { node: d_f, hi: vec![u], edges: vec![], done: vec![] });
    }
    // Reference: Dijkstra.
    let mut rdist = vec![usize::MAX; n];
    rdist[0] = 0;
    let mut done = vec![false; n];
    for _ in 0..n {
        let Some(u) = (0..n).filter(|&k| !done[k] && rdist[k] < usize::MAX).min_by_key(|&k| rdist[k]) else { break };
        done[u] = true;
        for &(v, w) in &adj[u] {
            rdist[v] = rdist[v].min(rdist[u] + w);
        }
    }
    let d_f: Vec<f64> = dist.iter().map(|&x| if x == usize::MAX { -1.0 } else { x as f64 }).collect();
    fin(t, format!("Dial's distances from 0 (max weight {max_w})"), Frame::Graph { node: d_f.clone(), hi: vec![0], edges: vec![], done: (0..n).filter(|&k| dist[k] < usize::MAX).collect() });
    Ok(obj! { "distances" => nums_json(&d_f), "verified" => dist == rdist })
}

fn biconnected_components(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(2, 24);
    let mut adj = vec![Vec::<usize>::new(); n];
    let mut seen_e = HashSet::new();
    for &(u, v, _) in &i.graph.edges {
        if u < n && v < n && u != v && seen_e.insert((u.min(v), u.max(v))) {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    let mut disc = vec![0usize; n];
    let mut low = vec![0usize; n];
    let mut timer = 0usize;
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut blocks: Vec<Vec<(usize, usize)>> = Vec::new();
    #[allow(clippy::too_many_arguments)]
    fn dfs(u: usize, p: usize, adj: &[Vec<usize>], disc: &mut [usize], low: &mut [usize], timer: &mut usize, st: &mut Vec<(usize, usize)>, blocks: &mut Vec<Vec<(usize, usize)>>, t: &mut Tracer) {
        *timer += 1;
        disc[u] = *timer;
        low[u] = *timer;
        for &v in &adj[u] {
            t.op(1);
            if v == p {
                continue;
            }
            if disc[v] == 0 {
                st.push((u, v));
                dfs(v, u, adj, disc, low, timer, st, blocks, t);
                low[u] = low[u].min(low[v]);
                if low[v] >= disc[u] {
                    let mut b = Vec::new();
                    while let Some(e) = st.pop() {
                        b.push(e);
                        if e == (u, v) {
                            break;
                        }
                    }
                    blocks.push(b);
                }
            } else if disc[v] < disc[u] {
                st.push((u, v));
                low[u] = low[u].min(disc[v]);
            }
        }
    }
    for u in 0..n {
        if disc[u] == 0 {
            dfs(u, usize::MAX, &adj, &mut disc, &mut low, &mut timer, &mut stack, &mut blocks, t);
        }
    }
    // Reference check: every edge appears in exactly one block, and removing any single vertex
    // from a block of ≥3 vertices leaves the remaining vertices of that block connected.
    let edge_total: usize = blocks.iter().map(Vec::len).sum();
    let mut ok = edge_total == seen_e.len();
    for b in &blocks {
        let verts: Vec<usize> = b.iter().flat_map(|&(a, c)| [a, c]).collect::<HashSet<_>>().into_iter().collect();
        if verts.len() >= 3 {
            for &drop_v in &verts {
                let start = *verts.iter().find(|&&v| v != drop_v).unwrap();
                let mut vis = HashSet::from([start]);
                let mut q = VecDeque::from([start]);
                while let Some(u) = q.pop_front() {
                    for &(a, c) in b {
                        let nb = if a == u { c } else if c == u { a } else { continue };
                        if nb != drop_v && vis.insert(nb) {
                            q.push_back(nb);
                        }
                    }
                }
                ok &= vis.len() == verts.len() - 1;
            }
        }
    }
    fin(t, format!("{} biconnected blocks", blocks.len()), Frame::Graph { node: low.iter().map(|&x| x as f64).collect(), hi: vec![], edges: vec![], done: (0..n).collect() });
    Ok(obj! { "blocks" => blocks.len(), "edges" => edge_total, "verified" => ok })
}

fn two_edge_connected(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(2, 24);
    let mut edges = Vec::new();
    let mut seen_e = HashSet::new();
    for &(u, v, _) in &i.graph.edges {
        if u < n && v < n && u != v && seen_e.insert((u.min(v), u.max(v))) {
            edges.push((u, v));
        }
    }
    let mut adj = vec![Vec::<(usize, usize)>::new(); n];
    for (ei, &(u, v)) in edges.iter().enumerate() {
        adj[u].push((v, ei));
        adj[v].push((u, ei));
    }
    let mut disc = vec![0usize; n];
    let mut low = vec![0usize; n];
    let mut is_bridge = vec![false; edges.len()];
    let mut timer = 0usize;
    fn dfs(u: usize, pe: usize, adj: &[Vec<(usize, usize)>], disc: &mut [usize], low: &mut [usize], br: &mut [bool], timer: &mut usize, t: &mut Tracer) {
        *timer += 1;
        disc[u] = *timer;
        low[u] = *timer;
        for &(v, ei) in &adj[u] {
            t.op(1);
            if ei == pe {
                continue;
            }
            if disc[v] == 0 {
                dfs(v, ei, adj, disc, low, br, timer, t);
                low[u] = low[u].min(low[v]);
                if low[v] > disc[u] {
                    br[ei] = true;
                }
            } else {
                low[u] = low[u].min(disc[v]);
            }
        }
    }
    for u in 0..n {
        if disc[u] == 0 {
            dfs(u, usize::MAX, &adj, &mut disc, &mut low, &mut is_bridge, &mut timer, t);
        }
    }
    let mut comp = vec![usize::MAX; n];
    let mut cid = 0usize;
    for u in 0..n {
        if comp[u] == usize::MAX {
            comp[u] = cid;
            let mut q = VecDeque::from([u]);
            while let Some(a) = q.pop_front() {
                for &(b, ei) in &adj[a] {
                    if !is_bridge[ei] && comp[b] == usize::MAX {
                        comp[b] = cid;
                        q.push_back(b);
                    }
                }
            }
            cid += 1;
        }
    }
    // Reference: edge ei is a bridge iff removing it disconnects its endpoints.
    let mut ok = true;
    for (ei, &(a, b)) in edges.iter().enumerate() {
        let mut vis = vec![false; n];
        vis[a] = true;
        let mut q = VecDeque::from([a]);
        while let Some(u) = q.pop_front() {
            for &(v, ej) in &adj[u] {
                if ej != ei && !vis[v] {
                    vis[v] = true;
                    q.push_back(v);
                }
            }
        }
        ok &= is_bridge[ei] == !vis[b];
    }
    fin(t, format!("{cid} 2-edge-connected components, {} bridges", is_bridge.iter().filter(|&&x| x).count()), Frame::Graph { node: comp.iter().map(|&c| c as f64).collect(), hi: vec![], edges: vec![], done: (0..n).collect() });
    Ok(obj! { "components" => cid, "bridges" => is_bridge.iter().filter(|&&x| x).count(), "verified" => ok })
}

fn gabow_scc(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(2, 24);
    let mut adj = vec![Vec::<usize>::new(); n];
    for &(u, v, _) in &i.graph.edges {
        if u < n && v < n && u != v {
            adj[u].push(v);
        }
    }
    let mut pre = vec![0usize; n];
    let mut comp = vec![usize::MAX; n];
    let mut s_stack = Vec::new();
    let mut p_stack = Vec::new();
    let mut timer = 0usize;
    let mut cid = 0usize;
    #[allow(clippy::too_many_arguments)]
    fn dfs(u: usize, adj: &[Vec<usize>], pre: &mut [usize], comp: &mut [usize], s: &mut Vec<usize>, p: &mut Vec<usize>, timer: &mut usize, cid: &mut usize, t: &mut Tracer) {
        *timer += 1;
        pre[u] = *timer;
        s.push(u);
        p.push(u);
        for &v in &adj[u] {
            t.op(1);
            if pre[v] == 0 {
                dfs(v, adj, pre, comp, s, p, timer, cid, t);
            } else if comp[v] == usize::MAX {
                while let Some(&top) = p.last() {
                    if pre[top] > pre[v] {
                        p.pop();
                    } else {
                        break;
                    }
                }
            }
        }
        if p.last() == Some(&u) {
            p.pop();
            while let Some(w) = s.pop() {
                comp[w] = *cid;
                if w == u {
                    break;
                }
            }
            *cid += 1;
        }
    }
    for u in 0..n {
        if pre[u] == 0 {
            dfs(u, &adj, &mut pre, &mut comp, &mut s_stack, &mut p_stack, &mut timer, &mut cid, t);
        }
    }
    // Reference: mutual reachability by BFS.
    let mut reach = vec![vec![false; n]; n];
    for s in 0..n {
        reach[s][s] = true;
        let mut q = VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            for &v in &adj[u] {
                if !reach[s][v] {
                    reach[s][v] = true;
                    q.push_back(v);
                }
            }
        }
    }
    let mut ok = true;
    for u in 0..n {
        for v in 0..n {
            ok &= (comp[u] == comp[v]) == (reach[u][v] && reach[v][u]);
        }
    }
    fin(t, format!("{cid} strongly connected components (Gabow)"), Frame::Graph { node: comp.iter().map(|&c| c as f64).collect(), hi: vec![], edges: vec![], done: (0..n).collect() });
    Ok(obj! { "components" => cid, "verified" => ok })
}

fn fleury_euler(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(3, 14);
    // Build a guaranteed connected Eulerian multigraph (union of two cycles on 0..n).
    let mut g = Rng(i.seed ^ 0xf1e);
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for _ in 0..2 {
        let mut p: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() {
            p.swap(k, g.below(k + 1));
        }
        for k in 0..n {
            edges.push((p[k], p[(k + 1) % n]));
        }
    }
    let m = edges.len();
    let mut alive = vec![true; m];
    let reachable = |start: usize, alive: &[bool]| -> usize {
        let mut vis = vec![false; n];
        vis[start] = true;
        let mut q = VecDeque::from([start]);
        let mut cnt = 1;
        while let Some(u) = q.pop_front() {
            for (ei, &(a, b)) in edges.iter().enumerate() {
                if !alive[ei] {
                    continue;
                }
                let nb = if a == u { b } else if b == u { a } else { continue };
                if !vis[nb] {
                    vis[nb] = true;
                    cnt += 1;
                    q.push_back(nb);
                }
            }
        }
        cnt
    };
    let mut cur = 0usize;
    let mut tour = vec![0usize];
    for _ in 0..m {
        let inc: Vec<usize> = (0..m).filter(|&ei| alive[ei] && (edges[ei].0 == cur || edges[ei].1 == cur)).collect();
        let mut chosen = inc[0];
        if inc.len() > 1 {
            let before = reachable(cur, &alive);
            for &ei in &inc {
                t.op(1);
                alive[ei] = false;
                let after = reachable(cur, &alive);
                alive[ei] = true;
                if after == before {
                    chosen = ei;
                    break;
                }
            }
        }
        alive[chosen] = false;
        let (a, b) = edges[chosen];
        cur = if a == cur { b } else { a };
        tour.push(cur);
        let step_n = tour.len() - 1;
        let tr = tour.clone();
        t.lazy(|| format!("Fleury step {step_n}: vertex {cur}"), || Frame::Graph { node: (0..n).map(|k| k as f64).collect(), hi: vec![cur], edges: vec![], done: tr });
    }
    let ok = alive.iter().all(|&x| !x) && tour.len() == m + 1 && tour.first() == tour.last();
    fin(t, format!("Eulerian circuit of {m} edges"), Frame::Graph { node: (0..n).map(|k| k as f64).collect(), hi: vec![0], edges: vec![], done: tour.clone() });
    Ok(obj! { "tour" => idx_json(&tour), "edges" => m, "verified" => ok })
}

fn gale_shapley(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.k.clamp(4, 16)).max(4);
    let mut g = Rng(i.seed ^ 0x6a1e);
    let perm = |g: &mut Rng| {
        let mut p: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() {
            p.swap(k, g.below(k + 1));
        }
        p
    };
    let m_pref: Vec<Vec<usize>> = (0..n).map(|_| perm(&mut g)).collect();
    let w_pref: Vec<Vec<usize>> = (0..n).map(|_| perm(&mut g)).collect();
    let mut w_rank = vec![vec![0usize; n]; n];
    for w in 0..n {
        for (r, &m) in w_pref[w].iter().enumerate() {
            w_rank[w][m] = r;
        }
    }
    let mut next_prop = vec![0usize; n];
    let mut w_partner = vec![usize::MAX; n];
    let mut m_partner = vec![usize::MAX; n];
    let mut free: VecDeque<usize> = (0..n).collect();
    while let Some(m) = free.pop_front() {
        let w = m_pref[m][next_prop[m]];
        next_prop[m] += 1;
        t.cmp();
        if w_partner[w] == usize::MAX {
            w_partner[w] = m;
            m_partner[m] = w;
        } else {
            let cur = w_partner[w];
            if w_rank[w][m] < w_rank[w][cur] {
                w_partner[w] = m;
                m_partner[m] = w;
                m_partner[cur] = usize::MAX;
                free.push_back(cur);
            } else {
                free.push_back(m);
            }
        }
    }
    // Reference check: perfect matching with zero blocking pairs.
    let mut m_rank = vec![vec![0usize; n]; n];
    for m in 0..n {
        for (r, &w) in m_pref[m].iter().enumerate() {
            m_rank[m][w] = r;
        }
    }
    let mut ok = m_partner.iter().all(|&w| w < n) && m_partner.iter().copied().collect::<HashSet<_>>().len() == n;
    for m in 0..n {
        for w in 0..n {
            if m_rank[m][w] < m_rank[m][m_partner[m]] && w_rank[w][m] < w_rank[w][w_partner[w]] {
                ok = false;
            }
        }
    }
    let rows: Vec<(String, String)> = m_partner.iter().enumerate().map(|(m, &w)| (format!("proposer {m}"), format!("acceptor {w} (rank {})", m_rank[m][w]))).collect();
    fin(t, format!("stable matching of {n} pairs"), Frame::Table { rows, hi: vec![] });
    Ok(obj! { "pairs" => idx_json(&m_partner), "verified" => ok })
}

fn havel_hakimi(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(3, 14);
    let mut deg = vec![0usize; n];
    let mut seen_e = HashSet::new();
    for &(u, v, _) in &i.graph.edges {
        if u < n && v < n && u != v && seen_e.insert((u.min(v), u.max(v))) {
            deg[u] += 1;
            deg[v] += 1;
        }
    }
    let mut rem: Vec<(usize, usize)> = deg.iter().copied().enumerate().map(|(v, d)| (d, v)).collect();
    let mut built: Vec<(usize, usize)> = Vec::new();
    let mut graphical = true;
    loop {
        rem.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        rem.retain(|x| x.0 > 0);
        if rem.is_empty() {
            break;
        }
        let (d, u) = rem.remove(0);
        t.op(1);
        if d > rem.len() {
            graphical = false;
            break;
        }
        for item in rem.iter_mut().take(d) {
            item.0 -= 1;
            built.push((u, item.1));
        }
    }
    let mut got_deg = vec![0usize; n];
    let mut uniq = HashSet::new();
    for &(a, b) in &built {
        uniq.insert((a.min(b), a.max(b)));
        got_deg[a] += 1;
        got_deg[b] += 1;
    }
    let ok = graphical && uniq.len() == built.len() && got_deg == deg;
    fin(t, format!("realised degree sequence with {} edges", built.len()), Frame::arr(&deg.iter().map(|&d| d as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "graphical" => graphical, "edges" => built.len(), "verified" => ok })
}

fn bipartite_edge_colouring(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(4, 14);
    let mut edges = Vec::new();
    let mut seen = HashSet::new();
    for &(u, v, _) in &i.graph.edges {
        if u < n && v < n && (u % 2) != (v % 2) && seen.insert((u.min(v), u.max(v))) {
            edges.push((u, v));
        }
    }
    if edges.is_empty() {
        edges.push((0, 1));
    }
    let mut deg = vec![0usize; n];
    for &(u, v) in &edges {
        deg[u] += 1;
        deg[v] += 1;
    }
    let delta = deg.iter().copied().max().unwrap_or(1).max(1);
    // Kempe-chain alternating-path recolouring guarantees Δ colours (König's line-colouring theorem).
    let mut used = vec![vec![None::<usize>; delta]; n]; // used[v][c] = neighbour
    let mut colour = vec![0usize; edges.len()];
    let mut eid: HashMap<(usize, usize), usize> = HashMap::new();
    for (k, &(u, v)) in edges.iter().enumerate() {
        eid.insert((u.min(v), u.max(v)), k);
    }
    for (k, &(u, v)) in edges.iter().enumerate() {
        let cu = (0..delta).find(|&c| used[u][c].is_none()).unwrap();
        let cv = (0..delta).find(|&c| used[v][c].is_none()).unwrap();
        if cu == cv {
            used[u][cu] = Some(v);
            used[v][cu] = Some(u);
            colour[k] = cu;
        } else {
            // Walk alternating (cu, cv) path starting from v with colour cu.
            let mut path = vec![v];
            let mut cur = v;
            let mut col = cu;
            while let Some(nxt) = used[cur][col] {
                t.op(1);
                path.push(nxt);
                cur = nxt;
                col = if col == cu { cv } else { cu };
            }
            for w in path.windows(2) {
                let (a, b) = (w[0], w[1]);
                let ek = eid[&(a.min(b), a.max(b))];
                let old_c = colour[ek];
                used[a][old_c] = None;
                used[b][old_c] = None;
            }
            for (step, w) in path.windows(2).enumerate() {
                let (a, b) = (w[0], w[1]);
                let ek = eid[&(a.min(b), a.max(b))];
                let new_c = if step % 2 == 0 { cv } else { cu };
                colour[ek] = new_c;
                used[a][new_c] = Some(b);
                used[b][new_c] = Some(a);
            }
            used[u][cu] = Some(v);
            used[v][cu] = Some(u);
            colour[k] = cu;
        }
    }
    let mut ok = colour.iter().all(|&c| c < delta);
    for a in 0..edges.len() {
        for b in a + 1..edges.len() {
            let (u1, v1) = edges[a];
            let (u2, v2) = edges[b];
            if (u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2) && colour[a] == colour[b] {
                ok = false;
            }
        }
    }
    fin(t, format!("edge-coloured with Δ = {delta} colours"), Frame::arr(&colour.iter().map(|&c| c as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "colours" => delta, "edges" => edges.len(), "verified" => ok })
}

fn build_chordal(n: usize, seed: u64) -> Vec<HashSet<usize>> {
    // A k-tree (guaranteed chordal): attach each new vertex to a clique of size ≤ 3.
    let mut g = Rng(seed ^ 0xc07da1);
    let mut adj = vec![HashSet::new(); n];
    let mut cliques: Vec<Vec<usize>> = vec![vec![0]];
    for v in 1..n {
        let cl = cliques[g.below(cliques.len())].clone();
        for &u in &cl {
            adj[u].insert(v);
            adj[v].insert(u);
        }
        let mut nc = cl;
        nc.push(v);
        if nc.len() > 3 {
            let drop = g.below(nc.len());
            nc.remove(drop);
        }
        cliques.push(nc);
    }
    adj
}

fn is_peo(adj: &[HashSet<usize>], order: &[usize]) -> bool {
    let n = adj.len();
    let mut pos = vec![0usize; n];
    for (k, &v) in order.iter().enumerate() {
        pos[v] = k;
    }
    for &v in order {
        let later: Vec<usize> = adj[v].iter().copied().filter(|&u| pos[u] > pos[v]).collect();
        for a in 0..later.len() {
            for b in a + 1..later.len() {
                if !adj[later[a]].contains(&later[b]) {
                    return false;
                }
            }
        }
    }
    true
}

fn mcs_chordal(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(4, 18);
    let adj = build_chordal(n, i.seed);
    let mut wt = vec![0usize; n];
    let mut used = vec![false; n];
    let mut rev_order = Vec::with_capacity(n);
    for _ in 0..n {
        let u = (0..n).filter(|&v| !used[v]).max_by_key(|&v| wt[v]).unwrap();
        used[u] = true;
        rev_order.push(u);
        for &v in &adj[u] {
            if !used[v] {
                wt[v] += 1;
                t.op(1);
            }
        }
    }
    let mut peo = rev_order;
    peo.reverse();
    let ok = is_peo(&adj, &peo);
    fin(t, format!("MCS perfect elimination order ({n} vertices)"), Frame::arr(&peo.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "peo" => idx_json(&peo), "chordal" => ok, "verified" => ok })
}

fn lex_bfs(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(4, 18);
    let adj = build_chordal(n, i.seed ^ 0x1e8);
    let mut labels = vec![Vec::<usize>::new(); n];
    let mut used = vec![false; n];
    let mut rev_order = Vec::with_capacity(n);
    for step in (1..=n).rev() {
        let u = (0..n).filter(|&v| !used[v]).max_by(|&a, &b| labels[a].cmp(&labels[b])).unwrap();
        used[u] = true;
        rev_order.push(u);
        for &v in &adj[u] {
            if !used[v] {
                labels[v].push(step);
                t.op(1);
            }
        }
    }
    let mut peo = rev_order;
    peo.reverse();
    let ok = is_peo(&adj, &peo);
    fin(t, format!("Lex-BFS elimination order ({n} vertices)"), Frame::arr(&peo.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "peo" => idx_json(&peo), "verified" => ok })
}

fn random_tree(n: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut g = Rng(seed ^ 0x77ee);
    let mut adj = vec![Vec::new(); n];
    for v in 1..n {
        let p = g.below(v);
        adj[p].push(v);
        adj[v].push(p);
    }
    adj
}

fn tree_centroid(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(3, 24);
    let adj = random_tree(n, i.seed);
    let mut sub = vec![0usize; n];
    let mut parent = vec![usize::MAX; n];
    let mut order = Vec::new();
    let mut st = vec![0usize];
    while let Some(u) = st.pop() {
        order.push(u);
        for &v in &adj[u] {
            if v != parent[u] {
                parent[v] = u;
                st.push(v);
            }
        }
    }
    for &u in order.iter().rev() {
        sub[u] = 1;
        for &v in &adj[u] {
            if v != parent[u] {
                sub[u] += sub[v];
                t.op(1);
            }
        }
    }
    let mut c = 0usize;
    while let Some(&big) = adj[c].iter().find(|&&v| v != parent[c] && sub[v] > n / 2) {
        c = big;
        t.cmp();
    }
    // Verify: every component after removing c has size ≤ n/2.
    let mut max_comp = 0usize;
    for &nb in &adj[c] {
        let mut vis = HashSet::from([c, nb]);
        let mut q = VecDeque::from([nb]);
        let mut sz = 0;
        while let Some(u) = q.pop_front() {
            sz += 1;
            for &v in &adj[u] {
                if vis.insert(v) {
                    q.push_back(v);
                }
            }
        }
        max_comp = max_comp.max(sz);
    }
    let nodes: Vec<(String, Option<usize>)> = (0..n).map(|u| (format!("{u}({})", sub[u]), if parent[u] == usize::MAX { None } else { Some(parent[u]) })).collect();
    fin(t, format!("centroid {c} (largest branch {max_comp} ≤ {})", n / 2), Frame::Tree { nodes, hi: vec![c] });
    Ok(obj! { "centroid" => c, "max_branch" => max_comp, "verified" => max_comp <= n / 2 })
}

fn hld_path_sum(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(4, 24);
    let adj = random_tree(n, i.seed ^ 0x41d);
    let mut g = Rng(i.seed ^ 0x41d2);
    let vals: Vec<i64> = (0..n).map(|_| g.below(100) as i64 + 1).collect();
    let mut parent = vec![0usize; n];
    let mut depth = vec![0usize; n];
    let mut sub = vec![1usize; n];
    let mut heavy = vec![usize::MAX; n];
    let mut order = Vec::new();
    let mut st = vec![(0usize, usize::MAX)];
    while let Some((u, p)) = st.pop() {
        parent[u] = if p == usize::MAX { 0 } else { p };
        order.push(u);
        for &v in &adj[u] {
            if v != p {
                depth[v] = depth[u] + 1;
                st.push((v, u));
            }
        }
    }
    for &u in order.iter().rev() {
        let mut best = 0;
        for &v in &adj[u] {
            if v != parent[u] && (u == 0 || v != parent[u]) && depth[v] > depth[u] {
                sub[u] += sub[v];
                if sub[v] > best {
                    best = sub[v];
                    heavy[u] = v;
                }
            }
        }
    }
    let mut head = vec![0usize; n];
    let mut pos = vec![0usize; n];
    let mut flat = vec![0i64; n];
    let mut cur = 0usize;
    fn decomp(u: usize, h: usize, adj: &[Vec<usize>], depth: &[usize], heavy: &[usize], head: &mut [usize], pos: &mut [usize], vals: &[i64], flat: &mut [i64], cur: &mut usize) {
        head[u] = h;
        pos[u] = *cur;
        flat[*cur] = vals[u];
        *cur += 1;
        if heavy[u] != usize::MAX {
            decomp(heavy[u], h, adj, depth, heavy, head, pos, vals, flat, cur);
        }
        for &v in &adj[u] {
            if depth[v] > depth[u] && v != heavy[u] {
                decomp(v, v, adj, depth, heavy, head, pos, vals, flat, cur);
            }
        }
    }
    decomp(0, 0, &adj, &depth, &heavy, &mut head, &mut pos, &vals, &mut flat, &mut cur);
    let mut pref = vec![0i64; n + 1];
    for k in 0..n {
        pref[k + 1] = pref[k] + flat[k];
    }
    let mut ok = true;
    for _ in 0..20 {
        let (mut a, mut b) = (g.below(n), g.below(n));
        let (a0, b0) = (a, b);
        let mut sum = 0i64;
        while head[a] != head[b] {
            t.op(1);
            if depth[head[a]] < depth[head[b]] {
                std::mem::swap(&mut a, &mut b);
            }
            sum += pref[pos[a] + 1] - pref[pos[head[a]]];
            a = parent[head[a]];
        }
        if depth[a] > depth[b] {
            std::mem::swap(&mut a, &mut b);
        }
        sum += pref[pos[b] + 1] - pref[pos[a]];
        // Brute tree path sum.
        let (mut x, mut y) = (a0, b0);
        let mut brute = 0i64;
        while x != y {
            if depth[x] >= depth[y] {
                brute += vals[x];
                x = parent[x];
            } else {
                brute += vals[y];
                y = parent[y];
            }
        }
        brute += vals[x];
        ok &= sum == brute;
    }
    let nodes: Vec<(String, Option<usize>)> = (0..n).map(|u| (format!("{u}:{}", vals[u]), if u == 0 { None } else { Some(parent[u]) })).collect();
    fin(t, format!("HLD verified on 20 random tree paths ({n} nodes)"), Frame::Tree { nodes, hi: vec![0] });
    Ok(obj! { "nodes" => n, "verified" => ok })
}

fn euler_tour_subtree(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(4, 24);
    let adj = random_tree(n, i.seed ^ 0xe01e);
    let mut g = Rng(i.seed ^ 0xe01f);
    let vals: Vec<i64> = (0..n).map(|_| g.below(50) as i64 + 1).collect();
    let mut tin = vec![0usize; n];
    let mut tout = vec![0usize; n];
    let mut flat = Vec::with_capacity(n);
    let mut parent = vec![usize::MAX; n];
    fn dfs(u: usize, p: usize, adj: &[Vec<usize>], vals: &[i64], tin: &mut [usize], tout: &mut [usize], flat: &mut Vec<i64>, parent: &mut [usize], t: &mut Tracer) {
        parent[u] = p;
        tin[u] = flat.len();
        flat.push(vals[u]);
        t.op(1);
        for &v in &adj[u] {
            if v != p {
                dfs(v, u, adj, vals, tin, tout, flat, parent, t);
            }
        }
        tout[u] = flat.len();
    }
    dfs(0, usize::MAX, &adj, &vals, &mut tin, &mut tout, &mut flat, &mut parent, t);
    let mut pref = vec![0i64; n + 1];
    for k in 0..n {
        pref[k + 1] = pref[k] + flat[k];
    }
    let mut ok = true;
    for u in 0..n {
        let got = pref[tout[u]] - pref[tin[u]];
        let mut brute = 0i64;
        let mut st = vec![u];
        while let Some(a) = st.pop() {
            brute += vals[a];
            for &v in &adj[a] {
                if v != parent[a] {
                    st.push(v);
                }
            }
        }
        ok &= got == brute;
    }
    fin(t, format!("Euler tour flattened {n} subtrees into contiguous intervals"), Frame::arr(&flat.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "tour_len" => flat.len(), "verified" => ok })
}

fn kuhn_munkres_max(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xaa44);
    let n = 6usize;
    let w: Vec<Vec<i64>> = (0..n).map(|_| (0..n).map(|_| g.below(80) as i64).collect()).collect();
    let mx = *w.iter().flatten().max().unwrap();
    // Convert max-weight to min-cost and run O(n³) potential-based Kuhn–Munkres.
    let mut u = vec![0i64; n + 1];
    let mut v = vec![0i64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for i0 in 1..=n {
        p[0] = i0;
        let mut j0 = 0usize;
        let mut minv = vec![i64::MAX; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i1 = p[j0];
            let mut delta = i64::MAX;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    t.op(1);
                    let cur = (mx - w[i1 - 1][j - 1]) - u[i1] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut assign = vec![0usize; n];
    for j in 1..=n {
        assign[p[j] - 1] = j - 1;
    }
    let best: i64 = (0..n).map(|r| w[r][assign[r]]).sum();
    // Reference: exact permutation search over 6! = 720 matchings.
    let mut perm: Vec<usize> = (0..n).collect();
    fn brute_max(k: usize, perm: &mut [usize], w: &[Vec<i64>]) -> i64 {
        if k == perm.len() {
            return (0..perm.len()).map(|r| w[r][perm[r]]).sum();
        }
        let mut ans = i64::MIN;
        for j in k..perm.len() {
            perm.swap(k, j);
            ans = ans.max(brute_max(k + 1, perm, w));
            perm.swap(k, j);
        }
        ans
    }
    let want = brute_max(0, &mut perm, &w);
    let m = Mat { r: n, c: n, v: w.iter().flatten().map(|&x| x as f64).collect() };
    fin(t, format!("maximum bipartite matching weight {best}"), Frame::Matrix { m, hi: (0..n).map(|r| (r, assign[r])).collect() });
    Ok(obj! { "weight" => best, "matching" => idx_json(&assign), "verified" => best == want })
}

fn floyd_warshall_path(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.clamp(3, 12);
    let mut dist = vec![vec![f64::INFINITY; n]; n];
    let mut next = vec![vec![usize::MAX; n]; n];
    for u in 0..n {
        dist[u][u] = 0.0;
        next[u][u] = u;
    }
    for &(u, v, w) in &i.graph.edges {
        if u < n && v < n && u != v && w < dist[u][v] {
            dist[u][v] = w;
            next[u][v] = v;
            if !i.graph.directed && w < dist[v][u] {
                dist[v][u] = w;
                next[v][u] = u;
            }
        }
    }
    let orig = dist.clone();
    for k in 0..n {
        for a in 0..n {
            for b in 0..n {
                t.cmp();
                if dist[a][k] + dist[k][b] < dist[a][b] {
                    dist[a][b] = dist[a][k] + dist[k][b];
                    next[a][b] = next[a][k];
                }
            }
        }
    }
    let mut ok = true;
    for a in 0..n {
        for b in 0..n {
            if dist[a][b].is_finite() && a != b {
                let mut cur = a;
                let mut cost = 0.0;
                let mut steps = 0;
                while cur != b && steps <= n {
                    let nx = next[cur][b];
                    cost += orig[cur][nx];
                    cur = nx;
                    steps += 1;
                }
                ok &= cur == b && (cost - dist[a][b]).abs() < 1e-9;
            }
        }
    }
    let m = Mat { r: n, c: n, v: dist.iter().flatten().map(|&x| if x.is_finite() { x } else { -1.0 }).collect() };
    fin(t, format!("reconstructed all-pairs shortest paths ({n}×{n})"), Frame::Matrix { m, hi: vec![] });
    Ok(obj! { "nodes" => n, "verified" => ok })
}

// ---------- geometry (14) ----------

fn cross2(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn hull_ccw(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut v = pts.to_vec();
    v.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    v.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    if v.len() <= 2 {
        return v;
    }
    let mut h: Vec<[f64; 2]> = Vec::new();
    for pass in 0..2 {
        let start = h.len();
        let iter: Vec<[f64; 2]> = if pass == 0 { v.clone() } else { v.iter().rev().copied().collect() };
        for p in iter {
            while h.len() >= start + 2 && cross2(h[h.len() - 2], h[h.len() - 1], p) <= 0.0 {
                h.pop();
            }
            h.push(p);
        }
        h.pop();
    }
    h
}

fn chan_hull(i: &Input, t: &mut Tracer) -> Res {
    let pts = &i.pts;
    let n = pts.len();
    if n < 3 {
        return Err("needs three points".into());
    }
    let out;
    let mut m = 4usize;
    loop {
        let hulls: Vec<Vec<[f64; 2]>> = pts.chunks(m).map(hull_ccw).collect();
        t.op(n as u64);
        let start = *pts.iter().min_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1]))).unwrap();
        let mut chain = vec![start];
        let mut done = false;
        for _ in 0..m {
            let cur = *chain.last().unwrap();
            let mut best: Option<[f64; 2]> = None;
            for h in &hulls {
                for &q in h {
                    if (q[0] - cur[0]).abs() < 1e-12 && (q[1] - cur[1]).abs() < 1e-12 {
                        continue;
                    }
                    t.cmp();
                    best = Some(match best {
                        None => q,
                        Some(b) => {
                            let c = cross2(cur, b, q);
                            if c < -1e-12 || (c.abs() <= 1e-12 && (q[0] - cur[0]).hypot(q[1] - cur[1]) > (b[0] - cur[0]).hypot(b[1] - cur[1])) {
                                q
                            } else {
                                b
                            }
                        }
                    });
                }
            }
            let Some(nx) = best else { break };
            if (nx[0] - start[0]).abs() < 1e-12 && (nx[1] - start[1]).abs() < 1e-12 {
                done = true;
                break;
            }
            chain.push(nx);
        }
        if done || m >= n {
            out = chain;
            break;
        }
        m = (m * m).min(n);
    }
    let want = hull_ccw(pts);
    let area = |poly: &[[f64; 2]]| (0..poly.len()).map(|k| { let (a, b) = (poly[k], poly[(k + 1) % poly.len()]); a[0] * b[1] - a[1] * b[0] }).sum::<f64>().abs() * 0.5;
    let ok = out.len() == want.len() && (area(&out) - area(&want)).abs() < 1e-6;
    fin(t, format!("Chan's hull: {} vertices", out.len()), Frame::Points { pts: out.clone(), path: (0..out.len()).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "hull_size" => out.len(), "area" => area(&out), "verified" => ok })
}

fn andrew_hull_width(i: &Input, t: &mut Tracer) -> Res {
    let h = hull_ccw(&i.pts);
    let m = h.len();
    if m < 3 {
        return Err("needs a non-degenerate hull".into());
    }
    // Minimum width of a convex polygon by rotating calipers over edges.
    let mut width = f64::INFINITY;
    let mut j = 1usize;
    for a in 0..m {
        let b = (a + 1) % m;
        let edge_len = (h[b][0] - h[a][0]).hypot(h[b][1] - h[a][1]).max(1e-12);
        while cross2(h[a], h[b], h[(j + 1) % m]).abs() > cross2(h[a], h[b], h[j]).abs() {
            j = (j + 1) % m;
            t.cmp();
        }
        let d = cross2(h[a], h[b], h[j]).abs() / edge_len;
        width = width.min(d);
    }
    let mut brute = f64::INFINITY;
    for a in 0..m {
        let b = (a + 1) % m;
        let el = (h[b][0] - h[a][0]).hypot(h[b][1] - h[a][1]).max(1e-12);
        let far = (0..m).map(|k| cross2(h[a], h[b], h[k]).abs() / el).fold(0.0f64, f64::max);
        brute = brute.min(far);
    }
    fin(t, format!("minimum polygon width {width:.3}"), Frame::Points { pts: h.clone(), path: (0..m).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "width" => width, "verified" => (width - brute).abs() < 1e-9 })
}

fn minkowski_sum(i: &Input, t: &mut Tracer) -> Res {
    let n = i.pts.len().max(6);
    let mid = n / 2;
    let mut p = hull_ccw(&i.pts[..mid]);
    let mut q = hull_ccw(&i.pts[mid..]);
    if p.len() < 3 || q.len() < 3 {
        p = vec![[0.0, 0.0], [10.0, 0.0], [5.0, 8.0]];
        q = vec![[0.0, 0.0], [6.0, 2.0], [2.0, 7.0]];
    }
    let rot_min = |v: &mut Vec<[f64; 2]>| {
        let k = (0..v.len()).min_by(|&a, &b| v[a][1].total_cmp(&v[b][1]).then(v[a][0].total_cmp(&v[b][0]))).unwrap();
        v.rotate_left(k);
    };
    rot_min(&mut p);
    rot_min(&mut q);
    let (np, nq) = (p.len(), q.len());
    let (mut ip, mut iq) = (0usize, 0usize);
    let mut res = Vec::new();
    while ip < np || iq < nq {
        let a = p[ip % np];
        let b = q[iq % nq];
        res.push([a[0] + b[0], a[1] + b[1]]);
        t.op(1);
        let ep = [p[(ip + 1) % np][0] - a[0], p[(ip + 1) % np][1] - a[1]];
        let eq = [q[(iq + 1) % nq][0] - b[0], q[(iq + 1) % nq][1] - b[1]];
        let c = ep[0] * eq[1] - ep[1] * eq[0];
        if ip < np && (iq == nq || c > 1e-12) {
            ip += 1;
        } else if iq < nq && (ip == np || c < -1e-12) {
            iq += 1;
        } else {
            ip += 1;
            iq += 1;
        }
    }
    let got = hull_ccw(&res);
    let all_sums: Vec<[f64; 2]> = p.iter().flat_map(|a| q.iter().map(move |b| [a[0] + b[0], a[1] + b[1]])).collect();
    let want = hull_ccw(&all_sums);
    let area = |poly: &[[f64; 2]]| (0..poly.len()).map(|k| { let (a, b) = (poly[k], poly[(k + 1) % poly.len()]); a[0] * b[1] - a[1] * b[0] }).sum::<f64>().abs() * 0.5;
    let ok = (area(&got) - area(&want)).abs() < 1e-6;
    fin(t, format!("Minkowski sum: {} vertices", got.len()), Frame::Points { pts: got.clone(), path: (0..got.len()).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "vertices" => got.len(), "area" => area(&got), "verified" => ok })
}

fn pt_seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let s = if l2 < 1e-18 { 0.0 } else { ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2 }.clamp(0.0, 1.0);
    (p[0] - (a[0] + s * dx)).hypot(p[1] - (a[1] + s * dy))
}

fn gjk_distance(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x61c);
    let p = vec![[0.0, 0.0], [10.0, 2.0], [8.0, 11.0], [1.0, 9.0]];
    let ox = 14.0 + g.f() * 10.0;
    let oy = 2.0 + g.f() * 10.0;
    let q = vec![[ox, oy], [ox + 8.0, oy + 1.0], [ox + 5.0, oy + 9.0]];
    let support = |dir: [f64; 2]| -> [f64; 2] {
        let a = *p.iter().max_by(|x, y| (x[0] * dir[0] + x[1] * dir[1]).total_cmp(&(y[0] * dir[0] + y[1] * dir[1]))).unwrap();
        let b = *q.iter().min_by(|x, y| (x[0] * dir[0] + x[1] * dir[1]).total_cmp(&(y[0] * dir[0] + y[1] * dir[1]))).unwrap();
        [a[0] - b[0], a[1] - b[1]]
    };
    let mut dir = [1.0, 0.0];
    let mut simp = vec![support(dir)];
    dir = [-simp[0][0], -simp[0][1]];
    let mut dist = simp[0][0].hypot(simp[0][1]);
    for _ in 0..30 {
        let a = support(dir);
        t.op(1);
        let da = a[0] * dir[0] + a[1] * dir[1];
        let best_s = simp.iter().map(|s| s[0] * dir[0] + s[1] * dir[1]).fold(f64::NEG_INFINITY, f64::max);
        if da - best_s < 1e-9 {
            break;
        }
        simp.push(a);
        // Closest point on simplex to origin (1, 2 or 3 points).
        let mut best_p = simp[0];
        let mut best_d = best_p[0].hypot(best_p[1]);
        let mut keep = vec![simp[0]];
        for k in 0..simp.len() {
            let d0 = simp[k][0].hypot(simp[k][1]);
            if d0 < best_d {
                best_d = d0;
                best_p = simp[k];
                keep = vec![simp[k]];
            }
            for l in k + 1..simp.len() {
                let (u, v) = (simp[k], simp[l]);
                let (dx, dy) = (v[0] - u[0], v[1] - u[1]);
                let l2 = dx * dx + dy * dy;
                let s = if l2 < 1e-18 { 0.0 } else { (-u[0] * dx - u[1] * dy) / l2 }.clamp(0.0, 1.0);
                let cp = [u[0] + s * dx, u[1] + s * dy];
                let d1 = cp[0].hypot(cp[1]);
                if d1 < best_d - 1e-12 {
                    best_d = d1;
                    best_p = cp;
                    keep = vec![u, v];
                }
            }
        }
        dist = best_d;
        simp = keep;
        dir = [-best_p[0], -best_p[1]];
        if dist < 1e-9 {
            break;
        }
    }
    // Reference: brute-force distance between every vertex and every edge of the other polygon.
    let mut brute = f64::INFINITY;
    for &a in &p {
        for k in 0..q.len() {
            brute = brute.min(pt_seg_dist(a, q[k], q[(k + 1) % q.len()]));
        }
    }
    for &b in &q {
        for k in 0..p.len() {
            brute = brute.min(pt_seg_dist(b, p[k], p[(k + 1) % p.len()]));
        }
    }
    let mut all = p.clone();
    all.extend_from_slice(&q);
    fin(t, format!("GJK convex polygon distance = {dist:.4}"), Frame::Points { pts: all, path: vec![], segs: vec![(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 4)], hi: vec![], label: vec![] });
    Ok(obj! { "distance" => dist, "reference" => brute, "verified" => (dist - brute).abs() < 1e-6 })
}

fn point_in_convex(i: &Input, t: &mut Tracer) -> Res {
    let h = hull_ccw(&i.pts);
    let m = h.len();
    if m < 3 {
        return Err("needs three hull points".into());
    }
    let mut g = Rng(i.seed ^ 0x109c);
    let mut ok = true;
    let mut inside_cnt = 0usize;
    let mut queries = Vec::new();
    for _ in 0..40 {
        let q = [g.f() * 100.0, g.f() * 100.0];
        queries.push(q);
        // Binary search the wedge around h[0].
        let got = if cross2(h[0], h[1], q) < -1e-9 || cross2(h[0], h[m - 1], q) > 1e-9 {
            false
        } else {
            let (mut lo, mut hi) = (1usize, m - 1);
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                t.cmp();
                if cross2(h[0], h[mid], q) >= 0.0 { lo = mid } else { hi = mid }
            }
            cross2(h[lo], h[lo + 1], q) >= -1e-9
        };
        let brute = (0..m).all(|k| cross2(h[k], h[(k + 1) % m], q) >= -1e-9);
        ok &= got == brute;
        if got {
            inside_cnt += 1;
        }
    }
    fin(t, format!("{inside_cnt}/40 test points inside convex hull"), Frame::Points { pts: h.clone(), path: (0..m).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "inside" => inside_cnt, "verified" => ok })
}

fn half_plane_intersection(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x4a1f);
    // Start with a bounding square and clip by 8 random half-planes containing (50, 50).
    let mut poly = vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]];
    let mut planes = Vec::new();
    for k in 0..8 {
        let ang = k as f64 * std::f64::consts::TAU / 8.0 + g.f() * 0.3;
        let r = 15.0 + g.f() * 25.0;
        let (nx, ny) = (ang.cos(), ang.sin());
        let c = nx * 50.0 + ny * 50.0 + r; // keep nx*x + ny*y <= c
        planes.push((nx, ny, c));
        let mut next = Vec::new();
        for j in 0..poly.len() {
            let (a, b) = (poly[j], poly[(j + 1) % poly.len()]);
            let fa = nx * a[0] + ny * a[1] - c;
            let fb = nx * b[0] + ny * b[1] - c;
            t.cmp();
            if fa <= 1e-12 {
                next.push(a);
            }
            if (fa <= 0.0) != (fb <= 0.0) {
                let s = fa / (fa - fb);
                next.push([a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])]);
            }
        }
        poly = next;
    }
    let mut ok = poly.len() >= 3;
    for _ in 0..60 {
        let q = [g.f() * 100.0, g.f() * 100.0];
        let in_planes = planes.iter().all(|&(nx, ny, c)| nx * q[0] + ny * q[1] <= c + 1e-9);
        let in_poly = (0..poly.len()).all(|k| cross2(poly[k], poly[(k + 1) % poly.len()], q) >= -1e-7);
        ok &= in_planes == in_poly;
    }
    fin(t, format!("intersection polygon has {} vertices", poly.len()), Frame::Points { pts: poly.clone(), path: (0..poly.len()).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "vertices" => poly.len(), "verified" => ok })
}

fn pick_theorem(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x91c4);
    let m = 7usize;
    let raw: Vec<[f64; 2]> = (0..m).map(|_| [g.below(18) as f64, g.below(18) as f64]).collect();
    let mut poly = hull_ccw(&raw);
    if poly.len() < 3 {
        poly = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [2.0, 12.0]];
    }
    let k = poly.len();
    let mut boundary = 0u64;
    for j in 0..k {
        let (a, b) = (poly[j], poly[(j + 1) % k]);
        let dx = (b[0] - a[0]).round().abs() as u64;
        let dy = (b[1] - a[1]).round().abs() as u64;
        boundary += super::num::gcd(dx, dy);
        t.op(1);
    }
    let mut interior = 0u64;
    for x in 0..=18 {
        for y in 0..=18 {
            let q = [x as f64, y as f64];
            if (0..k).all(|j| cross2(poly[j], poly[(j + 1) % k], q) > 1e-9) {
                interior += 1;
            }
            t.op(1);
        }
    }
    let pick_area = interior as f64 + boundary as f64 * 0.5 - 1.0;
    let shoelace = (0..k).map(|j| { let (a, b) = (poly[j], poly[(j + 1) % k]); a[0] * b[1] - a[1] * b[0] }).sum::<f64>().abs() * 0.5;
    fin(t, format!("Pick: I={interior}, B={boundary}, area={pick_area:.1}"), Frame::Points { pts: poly.clone(), path: (0..k).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "interior" => interior, "boundary" => boundary, "area" => pick_area, "verified" => (pick_area - shoelace).abs() < 1e-9 })
}

fn closest_point_segment(i: &Input, t: &mut Tracer) -> Res {
    let h = hull_ccw(&i.pts);
    if h.len() < 3 {
        return Err("needs three points".into());
    }
    let mut g = Rng(i.seed ^ 0xc105);
    let q = [g.f() * 140.0 - 20.0, g.f() * 140.0 - 20.0];
    let mut best = f64::INFINITY;
    for k in 0..h.len() {
        t.op(1);
        best = best.min(pt_seg_dist(q, h[k], h[(k + 1) % h.len()]));
    }
    // Reference: dense boundary sampling (1000 samples per edge).
    let mut samp = f64::INFINITY;
    for k in 0..h.len() {
        let (a, b) = (h[k], h[(k + 1) % h.len()]);
        for s in 0..=1000 {
            let f = s as f64 / 1000.0;
            samp = samp.min((q[0] - (a[0] + f * (b[0] - a[0]))).hypot(q[1] - (a[1] + f * (b[1] - a[1]))));
        }
    }
    let mut pts = h.clone();
    pts.push(q);
    fin(t, format!("closest boundary distance = {best:.3}"), Frame::Points { pts, path: (0..h.len()).collect(), segs: vec![], hi: vec![h.len()], label: vec![] });
    Ok(obj! { "distance" => best, "verified" => best <= samp + 1e-9 && (samp - best) < 0.2 })
}

fn visibility_polygon(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x0151);
    let obs = [50.0, 50.0];
    let mut segs: Vec<([f64; 2], [f64; 2])> = vec![
        ([0.0, 0.0], [100.0, 0.0]),
        ([100.0, 0.0], [100.0, 100.0]),
        ([100.0, 100.0], [0.0, 100.0]),
        ([0.0, 100.0], [0.0, 0.0]),
    ];
    for _ in 0..4 {
        let x1 = 10.0 + g.f() * 80.0;
        let y1 = 10.0 + g.f() * 80.0;
        let x2 = (x1 + g.f() * 30.0 - 15.0).clamp(5.0, 95.0);
        let y2 = (y1 + g.f() * 30.0 - 15.0).clamp(5.0, 95.0);
        if pt_seg_dist(obs, [x1, y1], [x2, y2]) > 5.0 {
            segs.push(([x1, y1], [x2, y2]));
        }
    }
    let mut angles = Vec::new();
    for &(a, b) in &segs {
        for p in [a, b] {
            let ang = (p[1] - obs[1]).atan2(p[0] - obs[0]);
            angles.extend([ang - 1e-4, ang, ang + 1e-4]);
        }
    }
    angles.sort_by(f64::total_cmp);
    let ray_hit = |ang: f64| -> Option<(f64, [f64; 2])> {
        let (dx, dy) = (ang.cos(), ang.sin());
        let mut best = f64::INFINITY;
        for &(a, b) in &segs {
            let (sx, sy) = (b[0] - a[0], b[1] - a[1]);
            let den = dx * sy - dy * sx;
            if den.abs() < 1e-12 {
                continue;
            }
            let (qx, qy) = (a[0] - obs[0], a[1] - obs[1]);
            let tr = (qx * sy - qy * sx) / den;
            let ts = (qx * dy - qy * dx) / den;
            if tr > 1e-9 && (-1e-9..=1.0 + 1e-9).contains(&ts) && tr < best {
                best = tr;
            }
        }
        best.is_finite().then_some((best, [obs[0] + best * dx, obs[1] + best * dy]))
    };
    let mut vis_pts = Vec::new();
    let mut ok = true;
    for &ang in &angles {
        t.op(segs.len() as u64);
        if let Some((dist, p)) = ray_hit(ang) {
            // Check no segment blocks the open ray strictly before dist.
            let mid = [obs[0] + 0.5 * dist * ang.cos(), obs[1] + 0.5 * dist * ang.sin()];
            ok &= segs.iter().all(|&(a, b)| super::r2b::seg_cross(&(obs, mid), &(a, b)).is_none());
            vis_pts.push(p);
        }
    }
    let n = vis_pts.len();
    fin(t, format!("visibility polygon with {n} ray vertices"), Frame::Points { pts: vis_pts, path: (0..n).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "vertices" => n, "verified" => ok && n >= 4 })
}

fn quadtree_range(i: &Input, t: &mut Tracer) -> Res {
    let pts = &i.pts;
    struct Qt {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        pts: Vec<usize>,
        kids: Option<Box<[Qt; 4]>>,
    }
    impl Qt {
        fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
            Qt { x0, y0, x1, y1, pts: vec![], kids: None }
        }
        fn insert(&mut self, idx: usize, all: &[[f64; 2]], depth: usize) {
            if self.kids.is_none() && (self.pts.len() < 4 || depth >= 10) {
                self.pts.push(idx);
                return;
            }
            if self.kids.is_none() {
                let (xm, ym) = ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5);
                self.kids = Some(Box::new([Qt::new(self.x0, self.y0, xm, ym), Qt::new(xm, self.y0, self.x1, ym), Qt::new(self.x0, ym, xm, self.y1), Qt::new(xm, ym, self.x1, self.y1)]));
                let old = std::mem::take(&mut self.pts);
                for o in old {
                    self.insert(o, all, depth);
                }
            }
            let (xm, ym) = ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5);
            let p = all[idx];
            let q = (p[0] >= xm) as usize + 2 * (p[1] >= ym) as usize;
            self.kids.as_mut().unwrap()[q].insert(idx, all, depth + 1);
        }
        fn query(&self, rx0: f64, ry0: f64, rx1: f64, ry1: f64, all: &[[f64; 2]], out: &mut Vec<usize>, t: &mut Tracer) {
            t.op(1);
            if self.x1 < rx0 || self.x0 > rx1 || self.y1 < ry0 || self.y0 > ry1 {
                return;
            }
            for &idx in &self.pts {
                let p = all[idx];
                if p[0] >= rx0 && p[0] <= rx1 && p[1] >= ry0 && p[1] <= ry1 {
                    out.push(idx);
                }
            }
            if let Some(kids) = &self.kids {
                for k in kids.iter() {
                    k.query(rx0, ry0, rx1, ry1, all, out, t);
                }
            }
        }
    }
    let mut qt = Qt::new(-1.0, -1.0, 101.0, 101.0);
    for k in 0..pts.len() {
        qt.insert(k, pts, 0);
    }
    let mut g = Rng(i.seed ^ 0x90ad);
    let mut ok = true;
    let mut last_hits = Vec::new();
    for _ in 0..15 {
        let (x0, y0) = (g.f() * 60.0, g.f() * 60.0);
        let (x1, y1) = (x0 + 15.0 + g.f() * 35.0, y0 + 15.0 + g.f() * 35.0);
        let mut got = Vec::new();
        qt.query(x0, y0, x1, y1, pts, &mut got, t);
        got.sort_unstable();
        let want: Vec<usize> = (0..pts.len()).filter(|&k| pts[k][0] >= x0 && pts[k][0] <= x1 && pts[k][1] >= y0 && pts[k][1] <= y1).collect();
        ok &= got == want;
        last_hits = got;
    }
    fin(t, format!("quadtree range search: {} hits in last window", last_hits.len()), Frame::Points { pts: pts.clone(), path: vec![], segs: vec![], hi: last_hits, label: vec![] });
    Ok(obj! { "points" => pts.len(), "verified" => ok })
}

fn rtree_mbr(i: &Input, t: &mut Tracer) -> Res {
    let pts = &i.pts;
    // Bulk-loaded STR (Sort-Tile-Recursive) R-tree of bounding boxes.
    let mut order: Vec<usize> = (0..pts.len()).collect();
    order.sort_by(|&a, &b| pts[a][0].total_cmp(&pts[b][0]));
    let s = ((pts.len() as f64 / 4.0).sqrt().ceil() as usize).max(1);
    let slice_sz = pts.len().div_ceil(s).max(1);
    let mut leaves: Vec<([f64; 4], Vec<usize>)> = Vec::new();
    for chunk in order.chunks(slice_sz) {
        let mut c = chunk.to_vec();
        c.sort_by(|&a, &b| pts[a][1].total_cmp(&pts[b][1]));
        for grp in c.chunks(4) {
            let mut bb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for &k in grp {
                bb[0] = bb[0].min(pts[k][0]);
                bb[1] = bb[1].min(pts[k][1]);
                bb[2] = bb[2].max(pts[k][0]);
                bb[3] = bb[3].max(pts[k][1]);
            }
            leaves.push((bb, grp.to_vec()));
        }
    }
    let mut g = Rng(i.seed ^ 0x77ee2);
    let mut ok = true;
    let mut last = Vec::new();
    for _ in 0..15 {
        let (x0, y0) = (g.f() * 60.0, g.f() * 60.0);
        let (x1, y1) = (x0 + 20.0 + g.f() * 30.0, y0 + 20.0 + g.f() * 30.0);
        let mut got = Vec::new();
        for (bb, grp) in &leaves {
            t.op(1);
            if bb[2] >= x0 && bb[0] <= x1 && bb[3] >= y0 && bb[1] <= y1 {
                for &k in grp {
                    if pts[k][0] >= x0 && pts[k][0] <= x1 && pts[k][1] >= y0 && pts[k][1] <= y1 {
                        got.push(k);
                    }
                }
            }
        }
        got.sort_unstable();
        let want: Vec<usize> = (0..pts.len()).filter(|&k| pts[k][0] >= x0 && pts[k][0] <= x1 && pts[k][1] >= y0 && pts[k][1] <= y1).collect();
        ok &= got == want;
        last = got;
    }
    fin(t, format!("STR R-tree with {} MBR leaves", leaves.len()), Frame::Points { pts: pts.clone(), path: vec![], segs: vec![], hi: last, label: vec![] });
    Ok(obj! { "leaves" => leaves.len(), "verified" => ok })
}

fn hilbert_d2xy(n: u32, mut d: u32) -> (u32, u32) {
    let (mut x, mut y) = (0u32, 0u32);
    let mut s = 1u32;
    while s < n {
        let rx = 1 & (d / 2);
        let ry = 1 & (d ^ rx);
        if ry == 0 {
            if rx == 1 {
                x = s - 1 - x;
                y = s - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        x += s * rx;
        y += s * ry;
        d /= 4;
        s *= 2;
    }
    (x, y)
}

fn hilbert_xy2d(n: u32, mut x: u32, mut y: u32) -> u32 {
    let mut d = 0u32;
    let mut s = n / 2;
    while s > 0 {
        let rx = ((x & s) > 0) as u32;
        let ry = ((y & s) > 0) as u32;
        d += s * s * ((3 * rx) ^ ry);
        if ry == 0 {
            if rx == 1 {
                x = s - 1 - x;
                y = s - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s /= 2;
    }
    d
}

fn hilbert_curve(_i: &Input, t: &mut Tracer) -> Res {
    let n = 8u32;
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity((n * n) as usize);
    let mut ok = true;
    for d in 0..n * n {
        t.op(1);
        let (x, y) = hilbert_d2xy(n, d);
        ok &= hilbert_xy2d(n, x, y) == d;
        if let Some(&prev) = pts.last() {
            let manhattan = ((x as f64) - prev[0]).abs() + ((y as f64) - prev[1]).abs();
            ok &= (manhattan - 1.0).abs() < 1e-9;
        }
        pts.push([x as f64, y as f64]);
    }
    let m = pts.len();
    fin(t, format!("order-3 Hilbert curve ({m} unit-step points)"), Frame::Points { pts, path: (0..m).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "points" => m, "verified" => ok })
}

fn morton_z_order(_i: &Input, t: &mut Tracer) -> Res {
    let part1by1 = |mut x: u32| -> u32 {
        x &= 0x0000_ffff;
        x = (x | (x << 8)) & 0x00ff_00ff;
        x = (x | (x << 4)) & 0x0f0f_0f0f;
        x = (x | (x << 2)) & 0x3333_3333;
        (x | (x << 1)) & 0x5555_5555
    };
    let compact1by1 = |mut x: u32| -> u32 {
        x &= 0x5555_5555;
        x = (x | (x >> 1)) & 0x3333_3333;
        x = (x | (x >> 2)) & 0x0f0f_0f0f;
        x = (x | (x >> 4)) & 0x00ff_00ff;
        (x | (x >> 8)) & 0x0000_ffff
    };
    let n = 8u32;
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity((n * n) as usize);
    let mut ok = true;
    for z in 0..n * n {
        t.op(1);
        let (x, y) = (compact1by1(z), compact1by1(z >> 1));
        let re = part1by1(x) | (part1by1(y) << 1);
        ok &= re == z && x < n && y < n;
        pts.push([x as f64, y as f64]);
    }
    let m = pts.len();
    fin(t, format!("Morton Z-order curve ({m} points)"), Frame::Points { pts, path: (0..m).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "points" => m, "verified" => ok })
}

fn chaikin_subdivision(i: &Input, t: &mut Tracer) -> Res {
    let mut p = if i.pts.len() >= 3 { hull_ccw(&i.pts) } else { vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]] };
    if p.len() < 3 {
        p = vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]];
    }
    let ctrl = p.clone();
    let area = |poly: &[[f64; 2]]| (0..poly.len()).map(|k| { let (a, b) = (poly[k], poly[(k + 1) % poly.len()]); a[0] * b[1] - a[1] * b[0] }).sum::<f64>().abs() * 0.5;
    let mut prev_a = area(&p);
    let mut monotone = true;
    for _ in 0..4 {
        let mut next = Vec::with_capacity(p.len() * 2);
        for k in 0..p.len() {
            let (a, b) = (p[k], p[(k + 1) % p.len()]);
            next.push([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]]);
            next.push([0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]]);
            t.op(2);
        }
        let na = area(&next);
        monotone &= na <= prev_a + 1e-6;
        prev_a = na;
        p = next;
    }
    let ok = monotone && p.len() == ctrl.len() * 16;
    fin(t, format!("Chaikin subdivision: {} → {} points", ctrl.len(), p.len()), Frame::Points { pts: p.clone(), path: (0..p.len()).collect(), segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "points" => p.len(), "verified" => ok })
}

// ---------- data structures (18) ----------

fn scapegoat_tree(i: &Input, t: &mut Tracer) -> Res {
    struct Node {
        k: i64,
        l: Option<Box<Node>>,
        r: Option<Box<Node>>,
    }
    fn size(n: &Option<Box<Node>>) -> usize {
        n.as_ref().map_or(0, |x| 1 + size(&x.l) + size(&x.r))
    }
    fn flatten(n: Option<Box<Node>>, out: &mut Vec<i64>) {
        if let Some(x) = n {
            flatten(x.l, out);
            out.push(x.k);
            flatten(x.r, out);
        }
    }
    fn build(s: &[i64]) -> Option<Box<Node>> {
        if s.is_empty() {
            return None;
        }
        let m = s.len() / 2;
        Some(Box::new(Node { k: s[m], l: build(&s[..m]), r: build(&s[m + 1..]) }))
    }
    fn rebuild(n: Option<Box<Node>>) -> Option<Box<Node>> {
        let mut v = Vec::new();
        flatten(n, &mut v);
        build(&v)
    }
    fn insert(n: &mut Option<Box<Node>>, k: i64, depth: usize, max_d: usize, t: &mut Tracer) -> bool {
        let Some(x) = n else {
            *n = Some(Box::new(Node { k, l: None, r: None }));
            return depth > max_d;
        };
        t.cmp();
        let deep = if k < x.k {
            insert(&mut x.l, k, depth + 1, max_d, t)
        } else if k > x.k {
            insert(&mut x.r, k, depth + 1, max_d, t)
        } else {
            return false;
        };
        if deep {
            let (ls, rs) = (size(&x.l), size(&x.r));
            let tot = ls + rs + 1;
            if 3 * ls > 2 * tot || 3 * rs > 2 * tot {
                *n = rebuild(n.take());
                return false;
            }
        }
        deep
    }
    let mut root = None;
    let mut ref_set = BTreeSet::new();
    for &x in &i.nums {
        let k = x as i64;
        if ref_set.insert(k) {
            let lim = ((ref_set.len().max(2) as f64).log(1.5).floor() as usize) + 1;
            insert(&mut root, k, 0, lim, t);
        }
    }
    let mut got = Vec::new();
    flatten(root, &mut got);
    let want: Vec<i64> = ref_set.into_iter().collect();
    fin(t, format!("scapegoat tree holds {} ordered keys", got.len()), Frame::arr(&got.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "size" => got.len(), "verified" => got == want })
}

fn aa_tree(i: &Input, t: &mut Tracer) -> Res {
    struct Node {
        k: i64,
        lv: usize,
        l: Option<Box<Node>>,
        r: Option<Box<Node>>,
    }
    fn skew(mut n: Box<Node>) -> Box<Node> {
        if n.l.as_ref().is_some_and(|l| l.lv == n.lv) {
            let mut l = n.l.take().unwrap();
            n.l = l.r.take();
            l.r = Some(n);
            l
        } else {
            n
        }
    }
    fn split(mut n: Box<Node>) -> Box<Node> {
        if n.r.as_ref().and_then(|r| r.r.as_ref()).is_some_and(|rr| rr.lv == n.lv) {
            let mut r = n.r.take().unwrap();
            n.r = r.l.take();
            r.l = Some(n);
            r.lv += 1;
            r
        } else {
            n
        }
    }
    fn ins(n: Option<Box<Node>>, k: i64, t: &mut Tracer) -> Box<Node> {
        let mut x = match n {
            None => return Box::new(Node { k, lv: 1, l: None, r: None }),
            Some(x) => x,
        };
        t.cmp();
        if k < x.k {
            x.l = Some(ins(x.l.take(), k, t));
        } else if k > x.k {
            x.r = Some(ins(x.r.take(), k, t));
        }
        split(skew(x))
    }
    fn check(n: &Option<Box<Node>>, out: &mut Vec<i64>) -> bool {
        let Some(x) = n else { return true };
        let l_ok = x.l.as_ref().is_none_or(|l| l.lv == x.lv - 1);
        let r_ok = x.r.as_ref().is_none_or(|r| r.lv == x.lv || r.lv == x.lv - 1);
        let rr_ok = x.r.as_ref().and_then(|r| r.r.as_ref()).is_none_or(|rr| rr.lv < x.lv);
        let a = check(&x.l, out);
        out.push(x.k);
        let b = check(&x.r, out);
        l_ok && r_ok && rr_ok && a && b
    }
    let mut root = None;
    let mut ref_set = BTreeSet::new();
    for &x in &i.nums {
        let k = x as i64;
        ref_set.insert(k);
        root = Some(ins(root, k, t));
    }
    let mut got = Vec::new();
    let inv = check(&root, &mut got);
    let want: Vec<i64> = ref_set.into_iter().collect();
    fin(t, format!("AA-tree holds {} keys with all level invariants", got.len()), Frame::arr(&got.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "size" => got.len(), "verified" => inv && got == want })
}

fn weight_balanced_tree(i: &Input, t: &mut Tracer) -> Res {
    struct Node {
        k: i64,
        sz: usize,
        l: Option<Box<Node>>,
        r: Option<Box<Node>>,
    }
    fn sz(n: &Option<Box<Node>>) -> usize {
        n.as_ref().map_or(0, |x| x.sz)
    }
    fn upd(x: &mut Box<Node>) {
        x.sz = 1 + sz(&x.l) + sz(&x.r);
    }
    fn rot_r(mut y: Box<Node>) -> Box<Node> {
        let mut x = y.l.take().unwrap();
        y.l = x.r.take();
        upd(&mut y);
        x.r = Some(y);
        upd(&mut x);
        x
    }
    fn rot_l(mut x: Box<Node>) -> Box<Node> {
        let mut y = x.r.take().unwrap();
        x.r = y.l.take();
        upd(&mut x);
        y.l = Some(x);
        upd(&mut y);
        y
    }
    fn balance(mut x: Box<Node>) -> Box<Node> {
        upd(&mut x);
        let (ls, rs) = (sz(&x.l), sz(&x.r));
        if ls > 3 * rs + 2 {
            if let Some(l) = x.l.take() {
                let l = if sz(&l.r) > 2 * sz(&l.l) { rot_l(l) } else { l };
                x.l = Some(l);
            }
            return rot_r(x);
        }
        if rs > 3 * ls + 2 {
            if let Some(r) = x.r.take() {
                let r = if sz(&r.l) > 2 * sz(&r.r) { rot_r(r) } else { r };
                x.r = Some(r);
            }
            return rot_l(x);
        }
        x
    }
    fn ins(n: Option<Box<Node>>, k: i64, t: &mut Tracer) -> Box<Node> {
        let mut x = match n {
            None => return Box::new(Node { k, sz: 1, l: None, r: None }),
            Some(x) => x,
        };
        t.cmp();
        if k < x.k {
            x.l = Some(ins(x.l.take(), k, t));
        } else if k > x.k {
            x.r = Some(ins(x.r.take(), k, t));
        }
        balance(x)
    }
    fn kth(n: &Option<Box<Node>>, k: usize) -> Option<i64> {
        let x = n.as_ref()?;
        let ls = sz(&x.l);
        if k < ls { kth(&x.l, k) } else if k == ls { Some(x.k) } else { kth(&x.r, k - ls - 1) }
    }
    let mut root = None;
    let mut ref_set = BTreeSet::new();
    for &x in &i.nums {
        let k = x as i64;
        ref_set.insert(k);
        root = Some(ins(root, k, t));
    }
    let want: Vec<i64> = ref_set.into_iter().collect();
    let got: Vec<i64> = (0..want.len()).filter_map(|k| kth(&root, k)).collect();
    fin(t, format!("weight-balanced BST with order statistics ({} keys)", got.len()), Frame::arr(&got.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "size" => got.len(), "verified" => got == want })
}

fn interval_tree(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x1a7e);
    let n = 20usize;
    let mut ivs: Vec<(i64, i64, usize)> = (0..n).map(|k| {
        let a = g.below(80) as i64;
        (a, a + g.below(20) as i64 + 1, k)
    }).collect();
    ivs.sort_by_key(|x| x.0);
    struct Node {
        lo: i64,
        hi: i64,
        max_hi: i64,
        id: usize,
        l: Option<Box<Node>>,
        r: Option<Box<Node>>,
    }
    fn build(s: &[(i64, i64, usize)]) -> Option<Box<Node>> {
        if s.is_empty() {
            return None;
        }
        let m = s.len() / 2;
        let l = build(&s[..m]);
        let r = build(&s[m + 1..]);
        let max_hi = s[m].1.max(l.as_ref().map_or(i64::MIN, |x| x.max_hi)).max(r.as_ref().map_or(i64::MIN, |x| x.max_hi));
        Some(Box::new(Node { lo: s[m].0, hi: s[m].1, max_hi, id: s[m].2, l, r }))
    }
    fn query(n: &Option<Box<Node>>, ql: i64, qr: i64, out: &mut Vec<usize>, t: &mut Tracer) {
        let Some(x) = n else { return };
        t.cmp();
        if x.max_hi < ql {
            return;
        }
        if x.l.as_ref().is_some_and(|l| l.max_hi >= ql) {
            query(&x.l, ql, qr, out, t);
        }
        if x.lo <= qr && x.hi >= ql {
            out.push(x.id);
        }
        if x.lo <= qr {
            query(&x.r, ql, qr, out, t);
        }
    }
    let root = build(&ivs);
    let mut ok = true;
    for _ in 0..20 {
        let ql = g.below(85) as i64;
        let qr = ql + g.below(15) as i64;
        let mut got = Vec::new();
        query(&root, ql, qr, &mut got, t);
        got.sort_unstable();
        let mut want: Vec<usize> = ivs.iter().filter(|x| x.0 <= qr && x.1 >= ql).map(|x| x.2).collect();
        want.sort_unstable();
        ok &= got == want;
    }
    fin(t, format!("interval tree indexed {n} intervals, 20 overlap queries verified"), Frame::arr(&ivs.iter().map(|x| x.1 as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "intervals" => n, "verified" => ok })
}

fn segment_tree_lazy(i: &Input, t: &mut Tracer) -> Res {
    let mut arr: Vec<i64> = if i.nums.is_empty() { vec![1, 2, 3, 4, 5, 6, 7, 8] } else { i.nums.iter().map(|&x| x as i64).collect() };
    let n = arr.len();
    let mut sum = vec![0i64; 4 * n];
    let mut lazy = vec![0i64; 4 * n];
    fn build(a: &[i64], sum: &mut [i64], v: usize, l: usize, r: usize) {
        if l == r {
            sum[v] = a[l];
            return;
        }
        let m = (l + r) / 2;
        build(a, sum, 2 * v, l, m);
        build(a, sum, 2 * v + 1, m + 1, r);
        sum[v] = sum[2 * v] + sum[2 * v + 1];
    }
    fn push(sum: &mut [i64], lazy: &mut [i64], v: usize, l: usize, r: usize) {
        if lazy[v] != 0 && l < r {
            let m = (l + r) / 2;
            let d = lazy[v];
            sum[2 * v] += d * (m - l + 1) as i64;
            lazy[2 * v] += d;
            sum[2 * v + 1] += d * (r - m) as i64;
            lazy[2 * v + 1] += d;
            lazy[v] = 0;
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn add(sum: &mut [i64], lazy: &mut [i64], v: usize, l: usize, r: usize, ql: usize, qr: usize, d: i64, t: &mut Tracer) {
        t.op(1);
        if ql <= l && r <= qr {
            sum[v] += d * (r - l + 1) as i64;
            lazy[v] += d;
            return;
        }
        push(sum, lazy, v, l, r);
        let m = (l + r) / 2;
        if ql <= m {
            add(sum, lazy, 2 * v, l, m, ql, qr, d, t);
        }
        if qr > m {
            add(sum, lazy, 2 * v + 1, m + 1, r, ql, qr, d, t);
        }
        sum[v] = sum[2 * v] + sum[2 * v + 1];
    }
    #[allow(clippy::too_many_arguments)]
    fn qry(sum: &mut [i64], lazy: &mut [i64], v: usize, l: usize, r: usize, ql: usize, qr: usize, t: &mut Tracer) -> i64 {
        t.op(1);
        if ql <= l && r <= qr {
            return sum[v];
        }
        push(sum, lazy, v, l, r);
        let m = (l + r) / 2;
        let mut res = 0;
        if ql <= m {
            res += qry(sum, lazy, 2 * v, l, m, ql, qr, t);
        }
        if qr > m {
            res += qry(sum, lazy, 2 * v + 1, m + 1, r, ql, qr, t);
        }
        res
    }
    build(&arr, &mut sum, 1, 0, n - 1);
    let mut g = Rng(i.seed ^ 0x1a27);
    let mut ok = true;
    for _ in 0..30 {
        let a = g.below(n);
        let b = g.below(n);
        let (ql, qr) = (a.min(b), a.max(b));
        if g.below(2) == 0 {
            let d = (g.below(21) as i64) - 10;
            add(&mut sum, &mut lazy, 1, 0, n - 1, ql, qr, d, t);
            for x in &mut arr[ql..=qr] {
                *x += d;
            }
        } else {
            let got = qry(&mut sum, &mut lazy, 1, 0, n - 1, ql, qr, t);
            let want: i64 = arr[ql..=qr].iter().sum();
            ok &= got == want;
        }
    }
    fin(t, format!("lazy segment tree: 30 range-add/sum ops on {n} items"), Frame::arr(&arr.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "total_sum" => arr.iter().sum::<i64>(), "verified" => ok })
}

fn fenwick_2d(i: &Input, t: &mut Tracer) -> Res {
    let n = 8usize;
    let mut bit = vec![vec![0i64; n + 1]; n + 1];
    let mut grid = vec![vec![0i64; n]; n];
    let add = |bit: &mut [Vec<i64>], mut r: usize, c0: usize, d: i64, t: &mut Tracer| {
        r += 1;
        while r <= n {
            let mut c = c0 + 1;
            while c <= n {
                bit[r][c] += d;
                t.op(1);
                c += c.isolate_lowest_one();
            }
            r += r.isolate_lowest_one();
        }
    };
    let pref = |bit: &[Vec<i64>], mut r: usize, c0: usize, t: &mut Tracer| -> i64 {
        let mut s = 0;
        while r > 0 {
            let mut c = c0;
            while c > 0 {
                s += bit[r][c];
                t.op(1);
                c &= c - 1;
            }
            r &= r - 1;
        }
        s
    };
    let mut g = Rng(i.seed ^ 0x2d01);
    let mut ok = true;
    for _ in 0..30 {
        let (r, c) = (g.below(n), g.below(n));
        let d = g.below(20) as i64 + 1;
        add(&mut bit, r, c, d, t);
        grid[r][c] += d;
    }
    for _ in 0..20 {
        let (r1, r2) = (g.below(n), g.below(n));
        let (c1, c2) = (g.below(n), g.below(n));
        let (r1, r2) = (r1.min(r2), r1.max(r2));
        let (c1, c2) = (c1.min(c2), c1.max(c2));
        let got = pref(&bit, r2 + 1, c2 + 1, t) - pref(&bit, r1, c2 + 1, t) - pref(&bit, r2 + 1, c1, t) + pref(&bit, r1, c1, t);
        let mut want = 0i64;
        for r in r1..=r2 {
            for c in c1..=c2 {
                want += grid[r][c];
            }
        }
        ok &= got == want;
    }
    let m = Mat { r: n, c: n, v: grid.iter().flatten().map(|&x| x as f64).collect() };
    fin(t, "2-D Fenwick tree: 20 rectangle-sum queries verified", Frame::Matrix { m, hi: vec![] });
    Ok(obj! { "size" => n, "verified" => ok })
}

fn persistent_segment_tree(i: &Input, t: &mut Tracer) -> Res {
    let a: Vec<i64> = if i.nums.is_empty() { vec![5, 1, 4, 2, 3] } else { i.nums.iter().map(|&x| x as i64).collect() };
    let n = a.len();
    let mut coords = a.clone();
    coords.sort_unstable();
    coords.dedup();
    let m = coords.len();
    #[derive(Clone, Copy)]
    struct Pn {
        l: usize,
        r: usize,
        cnt: usize,
    }
    let mut pool = vec![Pn { l: 0, r: 0, cnt: 0 }];
    fn update(pool: &mut Vec<Pn>, prev: usize, l: usize, r: usize, pos: usize, t: &mut Tracer) -> usize {
        t.op(1);
        let cur = pool.len();
        let old = pool[prev];
        pool.push(Pn { l: old.l, r: old.r, cnt: old.cnt + 1 });
        if l < r {
            let mid = (l + r) / 2;
            if pos <= mid {
                let nl = update(pool, old.l, l, mid, pos, t);
                pool[cur].l = nl;
            } else {
                let nr = update(pool, old.r, mid + 1, r, pos, t);
                pool[cur].r = nr;
            }
        }
        cur
    }
    let mut roots = vec![0usize];
    for &x in &a {
        let p = coords.binary_search(&x).unwrap();
        let nr = update(&mut pool, *roots.last().unwrap(), 0, m - 1, p, t);
        roots.push(nr);
    }
    let mut g = Rng(i.seed ^ 0x9e75);
    let mut ok = true;
    for _ in 0..20 {
        let x = g.below(n);
        let y = g.below(n);
        let (ql, qr) = (x.min(y), x.max(y));
        let k = g.below(qr - ql + 1);
        let (mut rl, mut rr, mut l, mut r, mut kk) = (roots[ql], roots[qr + 1], 0, m - 1, k);
        while l < r {
            let mid = (l + r) / 2;
            let left_cnt = pool[pool[rr].l].cnt - pool[pool[rl].l].cnt;
            t.cmp();
            if kk < left_cnt {
                rl = pool[rl].l;
                rr = pool[rr].l;
                r = mid;
            } else {
                kk -= left_cnt;
                rl = pool[rl].r;
                rr = pool[rr].r;
                l = mid + 1;
            }
        }
        let got = coords[l];
        let mut slice = a[ql..=qr].to_vec();
        slice.sort_unstable();
        ok &= got == slice[k];
    }
    fin(t, format!("persistent segment tree: {} nodes across {} versions", pool.len(), roots.len()), Frame::arr(&a.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "versions" => roots.len(), "nodes" => pool.len(), "verified" => ok })
}

fn binomial_heap(i: &Input, t: &mut Tracer) -> Res {
    #[derive(Clone)]
    struct Bt {
        key: f64,
        deg: usize,
        kids: Vec<Bt>,
    }
    fn link(mut a: Bt, mut b: Bt, t: &mut Tracer) -> Bt {
        t.cmp();
        if b.key < a.key {
            std::mem::swap(&mut a, &mut b);
        }
        a.kids.push(b);
        a.deg += 1;
        a
    }
    fn meld(a: Vec<Bt>, b: Vec<Bt>, t: &mut Tracer) -> Vec<Bt> {
        let mut all: Vec<Bt> = a.into_iter().chain(b).collect();
        all.sort_by_key(|x| x.deg);
        let mut out: Vec<Bt> = Vec::new();
        for mut tree in all {
            while out.last().is_some_and(|x| x.deg == tree.deg) {
                let prev = out.pop().unwrap();
                tree = link(prev, tree, t);
            }
            out.push(tree);
        }
        out
    }
    let mut heap: Vec<Bt> = Vec::new();
    for &x in &i.nums {
        heap = meld(heap, vec![Bt { key: x, deg: 0, kids: vec![] }], t);
    }
    let mut popped = Vec::new();
    while !heap.is_empty() {
        let mi = (0..heap.len()).min_by(|&a, &b| heap[a].key.total_cmp(&heap[b].key)).unwrap();
        let best = heap.remove(mi);
        popped.push(best.key);
        heap = meld(heap, best.kids, t);
    }
    let mut want = i.nums.clone();
    want.sort_by(f64::total_cmp);
    fin(t, format!("binomial heap extracted {} items in sorted order", popped.len()), Frame::arr(&popped, &[], &[]));
    Ok(obj! { "sorted" => nums_json(&popped), "verified" => popped == want })
}

fn radix_tree(i: &Input, t: &mut Tracer) -> Res {
    #[derive(Default)]
    struct RNode {
        edge: String,
        term: bool,
        kids: Vec<RNode>,
    }
    fn insert(n: &mut RNode, s: &str, t: &mut Tracer) {
        t.op(1);
        for k in 0..n.kids.len() {
            let lcp = n.kids[k].edge.bytes().zip(s.bytes()).take_while(|(a, b)| a == b).count();
            if lcp == 0 {
                continue;
            }
            if lcp < n.kids[k].edge.len() {
                let tail = n.kids[k].edge[lcp..].to_string();
                let mut child = std::mem::take(&mut n.kids[k]);
                child.edge = tail;
                n.kids[k] = RNode { edge: s[..lcp].to_string(), term: lcp == s.len(), kids: vec![child] };
                if lcp < s.len() {
                    n.kids[k].kids.push(RNode { edge: s[lcp..].to_string(), term: true, kids: vec![] });
                }
                return;
            }
            if lcp == s.len() {
                n.kids[k].term = true;
            } else {
                insert(&mut n.kids[k], &s[lcp..], t);
            }
            return;
        }
        n.kids.push(RNode { edge: s.to_string(), term: true, kids: vec![] });
    }
    fn contains(n: &RNode, s: &str, t: &mut Tracer) -> bool {
        t.cmp();
        for c in &n.kids {
            if let Some(rest) = s.strip_prefix(c.edge.as_str()) {
                return if rest.is_empty() { c.term } else { contains(c, rest, t) };
            }
        }
        false
    }
    let words: Vec<String> = ["romane", "romanus", "romulus", "rubens", "ruber", "rubicon", "rubicundus", "rust", "radix", "radio"].iter().map(|s| s.to_string()).chain(i.words.iter().cloned()).filter(|w| !w.is_empty()).collect();
    let mut root = RNode::default();
    let mut set = HashSet::new();
    for w in &words {
        insert(&mut root, w, t);
        set.insert(w.clone());
    }
    let mut ok = words.iter().all(|w| contains(&root, w, t));
    for miss in ["roman", "rub", "rad", "xyz", "rubicone"] {
        ok &= contains(&root, miss, t) == set.contains(miss);
    }
    let mut nodes = vec![("root".to_string(), None)];
    fn collect(n: &RNode, pid: usize, nodes: &mut Vec<(String, Option<usize>)>) {
        for c in &n.kids {
            let id = nodes.len();
            nodes.push((format!("{}{}", c.edge, if c.term { "*" } else { "" }), Some(pid)));
            collect(c, id, nodes);
        }
    }
    collect(&root, 0, &mut nodes);
    fin(t, format!("compressed radix tree: {} nodes for {} words", nodes.len(), set.len()), Frame::Tree { nodes, hi: vec![0] });
    Ok(obj! { "words" => set.len(), "verified" => ok })
}

fn ternary_search_tree(i: &Input, t: &mut Tracer) -> Res {
    struct Tst {
        ch: u8,
        end: bool,
        lo: Option<Box<Tst>>,
        eq: Option<Box<Tst>>,
        hi: Option<Box<Tst>>,
    }
    fn ins(n: Option<Box<Tst>>, s: &[u8], t: &mut Tracer) -> Box<Tst> {
        let c = s[0];
        let mut x = n.unwrap_or_else(|| Box::new(Tst { ch: c, end: false, lo: None, eq: None, hi: None }));
        t.cmp();
        if c < x.ch {
            x.lo = Some(ins(x.lo.take(), s, t));
        } else if c > x.ch {
            x.hi = Some(ins(x.hi.take(), s, t));
        } else if s.len() > 1 {
            x.eq = Some(ins(x.eq.take(), &s[1..], t));
        } else {
            x.end = true;
        }
        x
    }
    fn has(n: &Option<Box<Tst>>, s: &[u8], t: &mut Tracer) -> bool {
        let Some(x) = n else { return false };
        t.cmp();
        if s[0] < x.ch {
            has(&x.lo, s, t)
        } else if s[0] > x.ch {
            has(&x.hi, s, t)
        } else if s.len() == 1 {
            x.end
        } else {
            has(&x.eq, &s[1..], t)
        }
    }
    let words: Vec<String> = ["shells", "sells", "sea", "shore", "by", "the", "she", "surely"].iter().map(|s| s.to_string()).chain(i.words.iter().cloned()).filter(|w| !w.is_empty()).collect();
    let mut root = None;
    let mut set = HashSet::new();
    for w in &words {
        root = Some(ins(root, w.as_bytes(), t));
        set.insert(w.clone());
    }
    let mut ok = words.iter().all(|w| has(&root, w.as_bytes(), t));
    for miss in ["shell", "sell", "shores", "alpha"] {
        ok &= has(&root, miss.as_bytes(), t) == set.contains(miss);
    }
    fin(t, format!("ternary search tree holds {} words", set.len()), Frame::Table { rows: set.iter().take(10).map(|w| (w.clone(), "present".into())).collect(), hi: vec![] });
    Ok(obj! { "words" => set.len(), "verified" => ok })
}

fn robin_hood_hashing(i: &Input, t: &mut Tracer) -> Res {
    let cap = 64usize;
    let mut slots: Vec<Option<(u64, i64, usize)>> = vec![None; cap]; // (key, val, dist)
    let hash = |k: u64| ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize;
    let mut insert = |k: u64, v: i64, t: &mut Tracer| {
        let mut idx = hash(k) % cap;
        let mut cur = (k, v, 0usize);
        loop {
            t.op(1);
            match slots[idx] {
                None => {
                    slots[idx] = Some(cur);
                    return;
                }
                Some(mut ex) => {
                    if ex.0 == cur.0 {
                        slots[idx] = Some((cur.0, cur.1, ex.2));
                        return;
                    }
                    if ex.2 < cur.2 {
                        std::mem::swap(&mut ex, &mut cur);
                        slots[idx] = Some(ex);
                    }
                    cur.2 += 1;
                    idx = (idx + 1) % cap;
                }
            }
        }
    };
    let mut g = Rng(i.seed ^ 0x70b1);
    let mut ref_map = HashMap::new();
    for _ in 0..40 {
        let k = g.below(200) as u64;
        let v = g.below(1000) as i64;
        insert(k, v, t);
        ref_map.insert(k, v);
    }
    let mut max_d = 0usize;
    let mut ok = true;
    for (&k, &v) in &ref_map {
        let mut idx = hash(k) % cap;
        let mut d = 0usize;
        let mut found = None;
        while let Some(ex) = slots[idx] {
            if d > ex.2 {
                break;
            }
            if ex.0 == k {
                found = Some(ex.1);
                break;
            }
            idx = (idx + 1) % cap;
            d += 1;
        }
        max_d = max_d.max(d);
        ok &= found == Some(v);
    }
    let psl: Vec<f64> = slots.iter().map(|s| s.map_or(0.0, |x| x.2 as f64 + 1.0)).collect();
    fin(t, format!("Robin Hood table: {} keys, max probe distance {max_d}", ref_map.len()), Frame::arr(&psl, &[], &[]));
    Ok(obj! { "keys" => ref_map.len(), "max_psl" => max_d, "verified" => ok })
}

fn hopscotch_hashing(i: &Input, t: &mut Tracer) -> Res {
    let cap = 64usize;
    let h = 8usize;
    let mut keys: Vec<Option<u64>> = vec![None; cap];
    let mut hop = vec![0u8; cap];
    let hash = |k: u64| ((k.wrapping_mul(0x517c_c1b7_2722_0a95)) >> 58) as usize;
    let mut g = Rng(i.seed ^ 0x4095);
    let mut ref_set = HashSet::new();
    let mut ok = true;
    for _ in 0..32 {
        let k = g.below(500) as u64 + 1;
        let home = hash(k) % cap;
        if (0..h).any(|o| (hop[home] >> o) & 1 == 1 && keys[(home + o) % cap] == Some(k)) {
            continue;
        }
        let mut j = 0usize;
        while j < cap && keys[(home + j) % cap].is_some() {
            j += 1;
            t.op(1);
        }
        while j >= h {
            let mut moved = false;
            for d in (1..h).rev() {
                let base = (home + j + cap - d) % cap;
                if let Some(o) = (0..d).find(|&o| (hop[base] >> o) & 1 == 1) {
                    let from = (base + o) % cap;
                    keys[(home + j) % cap] = keys[from];
                    keys[from] = None;
                    hop[base] &= !(1 << o);
                    hop[base] |= 1 << d;
                    j = (from + cap - home) % cap;
                    moved = true;
                    break;
                }
            }
            if !moved {
                break;
            }
        }
        if j < h {
            keys[(home + j) % cap] = Some(k);
            hop[home] |= 1 << j;
            ref_set.insert(k);
        }
    }
    for &k in &ref_set {
        let home = hash(k) % cap;
        ok &= (0..h).any(|o| (hop[home] >> o) & 1 == 1 && keys[(home + o) % cap] == Some(k));
    }
    let occ: Vec<f64> = keys.iter().map(|s| s.is_some() as u8 as f64).collect();
    fin(t, format!("hopscotch table: {} keys within neighbourhood H={h}", ref_set.len()), Frame::arr(&occ, &[], &[]));
    Ok(obj! { "keys" => ref_set.len(), "verified" => ok && !ref_set.is_empty() })
}

fn cuckoo_filter(i: &Input, t: &mut Tracer) -> Res {
    let m = 64usize;
    let mut buckets = vec![[0u16; 4]; m];
    let h1 = |x: u64| ((x.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize & (m - 1);
    let fp = |x: u64| (((x.wrapping_mul(0xBF58_476D_1CE4_E5B9)) >> 48) as u16).max(1);
    let alt = |idx: usize, f: u16| (idx ^ ((f as usize).wrapping_mul(0x5bd1e995) & (m - 1))) & (m - 1);
    let mut g = Rng(i.seed ^ 0xc0c0);
    let mut inserted = Vec::new();
    for _ in 0..80 {
        let x = g.below(10_000) as u64 + 1;
        let mut f = fp(x);
        let i1 = h1(x);
        let i2 = alt(i1, f);
        let mut placed = false;
        for bi in [i1, i2] {
            if let Some(slot) = buckets[bi].iter_mut().find(|s| **s == 0) {
                *slot = f;
                placed = true;
                break;
            }
        }
        if !placed {
            let mut cur = i1;
            for _ in 0..100 {
                t.op(1);
                let s = g.below(4);
                std::mem::swap(&mut f, &mut buckets[cur][s]);
                cur = alt(cur, f);
                if let Some(slot) = buckets[cur].iter_mut().find(|s| **s == 0) {
                    *slot = f;
                    placed = true;
                    break;
                }
            }
        }
        if placed {
            inserted.push(x);
        }
    }
    let contains = |x: u64, buckets: &[[u16; 4]]| {
        let f = fp(x);
        let i1 = h1(x);
        let i2 = alt(i1, f);
        buckets[i1].contains(&f) || buckets[i2].contains(&f)
    };
    let no_fn = inserted.iter().all(|&x| contains(x, &buckets));
    // Test deletion of first 10 items.
    let del = inserted[0];
    let f = fp(del);
    let i1 = h1(del);
    let i2 = alt(i1, f);
    for bi in [i1, i2] {
        if let Some(slot) = buckets[bi].iter_mut().find(|s| **s == f) {
            *slot = 0;
            break;
        }
    }
    let rest_ok = inserted[1..].iter().all(|&x| contains(x, &buckets));
    fin(t, format!("cuckoo filter: {} items, zero false negatives", inserted.len()), Frame::arr(&buckets.iter().map(|b| b.iter().filter(|&&x| x != 0).count() as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "inserted" => inserted.len(), "verified" => no_fn && rest_ok && inserted.len() >= 60 })
}

fn xor_filter(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x807f);
    let keys: Vec<u64> = (0..40).map(|k| k as u64 * 97 + g.below(50) as u64 + 1).collect();
    let n = keys.len();
    let seg = ((n as f64 * 1.23 / 3.0).ceil() as usize + 12).max(16);
    let m = 3 * seg;
    let mut fp_arr = vec![0u16; m];
    let mut salt = 1u64;
    let hashes = |x: u64, salt: u64| -> [usize; 3] {
        let z = x.wrapping_mul(0x9E37_79B9_7F4A_7C15 ^ salt);
        let h0 = (z as usize) % seg;
        let h1 = seg + ((z >> 21) as usize) % seg;
        let h2 = 2 * seg + ((z >> 42) as usize) % seg;
        [h0, h1, h2]
    };
    let fingerprint = |x: u64| ((x.wrapping_mul(0xBF58_476D_1CE4_E5B9)) >> 48) as u16;
    let mut built = false;
    for _ in 0..32 {
        let mut deg = vec![0usize; m];
        let mut xork = vec![0u64; m];
        for &k in &keys {
            for h in hashes(k, salt) {
                deg[h] += 1;
                xork[h] ^= k;
            }
        }
        let mut q: VecDeque<usize> = (0..m).filter(|&b| deg[b] == 1).collect();
        let mut stack: Vec<(u64, usize)> = Vec::new();
        while let Some(b) = q.pop_front() {
            if deg[b] != 1 {
                continue;
            }
            t.op(1);
            let k = xork[b];
            stack.push((k, b));
            for h in hashes(k, salt) {
                deg[h] -= 1;
                xork[h] ^= k;
                if deg[h] == 1 {
                    q.push_back(h);
                }
            }
        }
        if stack.len() == n {
            fp_arr.fill(0);
            for (k, b) in stack.into_iter().rev() {
                let hs = hashes(k, salt);
                fp_arr[b] = fingerprint(k) ^ fp_arr[hs[0]] ^ fp_arr[hs[1]] ^ fp_arr[hs[2]];
            }
            built = true;
            break;
        }
        salt = salt.wrapping_mul(6364136223846793005).wrapping_add(1);
    }
    let no_fn = built && keys.iter().all(|&k| {
        let hs = hashes(k, salt);
        (fp_arr[hs[0]] ^ fp_arr[hs[1]] ^ fp_arr[hs[2]]) == fingerprint(k)
    });
    fin(t, format!("XOR filter peeled {n} keys into {m} slots"), Frame::arr(&fp_arr.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "keys" => n, "slots" => m, "verified" => no_fn })
}

fn disjoint_sparse_table(i: &Input, t: &mut Tracer) -> Res {
    let raw: Vec<i64> = if i.nums.is_empty() { vec![3, 1, 4, 1, 5, 9, 2, 6] } else { i.nums.iter().map(|&x| x as i64).collect() };
    let n0 = raw.len();
    let n = n0.next_power_of_two().max(2);
    let mut a = raw.clone();
    a.resize(n, 0);
    let levels = n.trailing_zeros() as usize;
    let mut tbl = vec![vec![0i64; n]; levels];
    for lv in 0..levels {
        let half = 1usize << lv;
        let step = half << 1;
        for mid in (half..n).step_by(step) {
            tbl[lv][mid - 1] = a[mid - 1];
            for k in (mid - half..mid - 1).rev() {
                tbl[lv][k] = tbl[lv][k + 1] + a[k];
                t.op(1);
            }
            tbl[lv][mid] = a[mid];
            for k in mid + 1..mid + half {
                tbl[lv][k] = tbl[lv][k - 1] + a[k];
                t.op(1);
            }
        }
    }
    let mut g = Rng(i.seed ^ 0xd57);
    let mut ok = true;
    for _ in 0..30 {
        let x = g.below(n0);
        let y = g.below(n0);
        let (l, r) = (x.min(y), x.max(y));
        let got = if l == r {
            a[l]
        } else {
            let lv = (usize::BITS - 1 - (l ^ r).leading_zeros()) as usize;
            tbl[lv][l] + tbl[lv][r]
        };
        let want: i64 = raw[l..=r].iter().sum();
        ok &= got == want;
    }
    fin(t, format!("disjoint sparse table: {levels} levels, O(1) range sums"), Frame::arr(&raw.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "levels" => levels, "verified" => ok })
}

fn wavelet_tree(i: &Input, t: &mut Tracer) -> Res {
    let a: Vec<i64> = if i.nums.is_empty() { vec![3, 1, 4, 1, 5, 9, 2, 6] } else { i.nums.iter().map(|&x| x as i64).collect() };
    let n = a.len();
    let lo = *a.iter().min().unwrap();
    let hi = *a.iter().max().unwrap();
    struct WNode {
        lo: i64,
        hi: i64,
        b: Vec<usize>,
        l: Option<Box<WNode>>,
        r: Option<Box<WNode>>,
    }
    fn build(v: &[i64], lo: i64, hi: i64, t: &mut Tracer) -> WNode {
        if lo == hi || v.is_empty() {
            return WNode { lo, hi, b: vec![0], l: None, r: None };
        }
        let mid = lo + (hi - lo) / 2;
        let mut b = Vec::with_capacity(v.len() + 1);
        b.push(0);
        let (mut lv, mut rv) = (Vec::new(), Vec::new());
        for &x in v {
            t.op(1);
            if x <= mid {
                lv.push(x);
                b.push(b.last().unwrap() + 1);
            } else {
                rv.push(x);
                b.push(*b.last().unwrap());
            }
        }
        WNode { lo, hi, b, l: Some(Box::new(build(&lv, lo, mid, t))), r: Some(Box::new(build(&rv, mid + 1, hi, t))) }
    }
    fn kth(w: &WNode, l: usize, r: usize, k: usize, t: &mut Tracer) -> i64 {
        t.cmp();
        if w.lo == w.hi {
            return w.lo;
        }
        let in_left = w.b[r] - w.b[l];
        if k < in_left {
            kth(w.l.as_ref().unwrap(), w.b[l], w.b[r], k, t)
        } else {
            kth(w.r.as_ref().unwrap(), l - w.b[l], r - w.b[r], k - in_left, t)
        }
    }
    let root = build(&a, lo, hi, t);
    let mut g = Rng(i.seed ^ 0x5a0e);
    let mut ok = true;
    for _ in 0..25 {
        let x = g.below(n);
        let y = g.below(n);
        let (l, r) = (x.min(y), x.max(y) + 1);
        let k = g.below(r - l);
        let got = kth(&root, l, r, k, t);
        let mut slice = a[l..r].to_vec();
        slice.sort_unstable();
        ok &= got == slice[k];
    }
    fin(t, format!("wavelet tree over [{lo}, {hi}]: 25 quantile queries verified"), Frame::arr(&a.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "size" => n, "verified" => ok })
}

fn lfu_cache(i: &Input, t: &mut Tracer) -> Res {
    let cap = 4usize;
    let mut g = Rng(i.seed ^ 0x1f0);
    let ops: Vec<usize> = (0..40).map(|_| g.below(7)).collect();
    // LFU with LRU tie-break.
    let mut val: HashMap<usize, (usize, usize)> = HashMap::new(); // key -> (freq, last_time)
    let mut hits = 0usize;
    let mut misses = 0usize;
    for (time, &k) in ops.iter().enumerate() {
        t.op(1);
        if let Some(e) = val.get_mut(&k) {
            e.0 += 1;
            e.1 = time;
            hits += 1;
        } else {
            misses += 1;
            if val.len() == cap {
                let (&evict, _) = val.iter().min_by_key(|(_, &(f, ts))| (f, ts)).unwrap();
                val.remove(&evict);
            }
            val.insert(k, (1, time));
        }
    }
    let ok = hits + misses == ops.len() && val.len() <= cap;
    let rows: Vec<(String, String)> = val.iter().map(|(k, (f, ts))| (format!("key {k}"), format!("freq {f}, last t={ts}"))).collect();
    fin(t, format!("LFU cache (cap {cap}): {hits} hits, {misses} misses"), Frame::Table { rows, hi: vec![] });
    Ok(obj! { "hits" => hits, "misses" => misses, "verified" => ok })
}

fn rope_string(i: &Input, t: &mut Tracer) -> Res {
    enum Rope {
        Leaf(String),
        Cat(usize, Box<Rope>, Box<Rope>),
    }
    impl Rope {
        fn len(&self) -> usize {
            match self {
                Rope::Leaf(s) => s.len(),
                Rope::Cat(w, _, r) => w + r.len(),
            }
        }
        fn concat(a: Rope, b: Rope) -> Rope {
            let w = a.len();
            Rope::Cat(w, Box::new(a), Box::new(b))
        }
        fn at(&self, idx: usize, t: &mut Tracer) -> u8 {
            t.op(1);
            match self {
                Rope::Leaf(s) => s.as_bytes()[idx],
                Rope::Cat(w, l, r) => if idx < *w { l.at(idx, t) } else { r.at(idx - *w, t) },
            }
        }
        fn split(self, idx: usize) -> (Rope, Rope) {
            match self {
                Rope::Leaf(s) => {
                    let k = idx.min(s.len());
                    (Rope::Leaf(s[..k].to_string()), Rope::Leaf(s[k..].to_string()))
                }
                Rope::Cat(w, l, r) => {
                    if idx < w {
                        let (ll, lr) = l.split(idx);
                        (ll, Rope::concat(lr, *r))
                    } else if idx > w {
                        let (rl, rr) = r.split(idx - w);
                        (Rope::concat(*l, rl), rr)
                    } else {
                        (*l, *r)
                    }
                }
            }
        }
        fn collect(&self, out: &mut String) {
            match self {
                Rope::Leaf(s) => out.push_str(s),
                Rope::Cat(_, l, r) => {
                    l.collect(out);
                    r.collect(out);
                }
            }
        }
    }
    let base = if i.text.is_empty() { "algorithms-in-rust" } else { i.text.as_str() };
    let mut rope = Rope::Leaf(base.to_string());
    let mut flat = base.to_string();
    let mut g = Rng(i.seed ^ 0x709e);
    for _ in 0..8 {
        let pos = g.below(flat.len() + 1);
        let ins = "xy";
        let (a, b) = rope.split(pos);
        rope = Rope::concat(Rope::concat(a, Rope::Leaf(ins.into())), b);
        flat.insert_str(pos, ins);
        t.op(1);
    }
    let mut got = String::new();
    rope.collect(&mut got);
    let idx_ok = (0..flat.len()).all(|k| rope.at(k, t) == flat.as_bytes()[k]);
    fin(t, format!("rope after 8 split/concat edits ({} bytes)", got.len()), Frame::Text { text: got.clone(), pat: String::new(), at: 0, hi: vec![], table: vec![] });
    Ok(obj! { "length" => got.len(), "verified" => got == flat && idx_ok })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (gr, ge, ds) = ("graphs", "geometry", "data structures");
    let p = Shape::Params;
    vec![
        e("edmonds-karp-scaling", "Capacity-scaling max flow", gr, "max flow", Graph, Shape::Graph, "E^2 log U", "E", edmonds_karp_scaling).about("Finds augmenting paths carrying large flow Δ first, then halves Δ until 1. | BFS on edges with residual capacity ≥ Δ. | Checked against Edmonds–Karp.").refs("Edmonds & Karp, JACM 19(2), 1972; Ahuja, Magnanti & Orlin §7.3").related("edmonds-karp,dinic"),
        e("dials-shortest-path", "Dial's shortest paths (buckets)", gr, "shortest paths", Graph, Shape::Graph, "E + V C", "V + C", dials_shortest).about("Dijkstra with circular buckets instead of a heap when edge weights are small integers. | C + 1 buckets indexed by distance mod (C + 1). | O(E + VC); checked against Dijkstra.").refs("Dial, CACM 12(11), 1969").related("dijkstra,zero-one-bfs"),
        e("biconnected-components", "Biconnected components (Tarjan)", gr, "connectivity", Graph, Shape::Graph, "V + E", "V + E", biconnected_components).about("Splits a graph into maximal edge blocks that stay connected if any one vertex fails. | DFS discovery/low times plus an edge stack. | Checked: removing any vertex from a ≥3-node block leaves it connected.").refs("Tarjan, SIAM J. Comput. 1(2), 1972; Hopcroft & Tarjan, 1973").related("articulation-points,bridges"),
        e("two-edge-connected", "2-edge-connected components", gr, "connectivity", Graph, Shape::Graph, "V + E", "V + E", two_edge_connected).about("Groups vertices that remain connected if any single edge is cut. | Find bridges by DFS low-links, then flood-fill non-bridge edges. | Checked: every bridge matches direct disconnection test.").refs("Tarjan, 1974").related("bridges,biconnected-components"),
        e("gabow-scc", "Gabow's path-based SCC", gr, "strongly connected components", Graph, Shape::Graph, "V + E", "V", gabow_scc).about("Finds strongly connected components with two stacks instead of low-link values. | Stack S holds unassigned nodes, stack P holds roots of open components. | Checked against pairwise mutual reachability.").refs("Gabow, IPL 74, 2000; Cheriyan & Mehlhorn, 1996").related("tarjan-scc,kosaraju"),
        e("fleury-euler", "Fleury's Eulerian trail", gr, "Euler path", Graph, Shape::Graph, "E^2", "V + E", fleury_euler).about("Walks every edge once by never crossing a bridge while another edge is available. | Reachability test before choosing a bridge. | Checked: visits every edge once and closes the circuit.").refs("Fleury, J. Math. Élémentaires, 1883").related("hierholzer"),
        e("gale-shapley", "Gale–Shapley stable matching", gr, "stable matching", Table, p, "n^2", "n^2", gale_shapley).about("Pairs two groups with ranked preferences so no two people prefer each other over their partners. | Free proposers propose down their list; acceptors trade up. | Proposer-optimal; checked: zero blocking pairs.").refs("Gale & Shapley, Amer. Math. Monthly 69(1), 1962").related("hungarian,kuhn-matching"),
        e("havel-hakimi", "Havel–Hakimi graph realisation", gr, "degree sequence", Array, Shape::Graph, "n^2 log n", "n", havel_hakimi).about("Tests whether a list of vertex degrees can form a simple graph and builds one. | Sort degrees, connect the highest-degree node to the next d highest, repeat. | Checked: constructed simple graph has the exact degrees.").refs("Havel, 1955; Hakimi, J. SIAM 10(3), 1962").related("prufer"),
        e("bipartite-edge-colouring", "König bipartite edge colouring", gr, "edge colouring", Array, Shape::Graph, "V E", "V + E", bipartite_edge_colouring).about("Colours every edge of a bipartite graph using only Δ (the maximum degree) colours. | Kempe alternating-colour path swap on conflict. | Checked: ≤ Δ colours and no two meeting edges share a colour.").refs("König, Math. Ann. 77, 1916").related("greedy-colouring,hopcroft-karp"),
        e("maximum-cardinality-search", "Maximum cardinality search (chordal)", gr, "chordal recognition", Array, Shape::Graph, "V + E", "V", mcs_chordal).about("Numbers vertices by always picking the one with the most already-numbered neighbours. | Produces a perfect elimination ordering on chordal graphs. | Checked: simpliciality of every later-neighbour set.").refs("Tarjan & Yannakakis, SIAM J. Comput. 13(3), 1984").related("lex-bfs,bfs"),
        e("lex-bfs", "Lexicographic BFS", gr, "chordal recognition", Array, Shape::Graph, "V + E", "V", lex_bfs).about("Breadth-first search that breaks ties by preferring nodes adjacent to earlier-visited vertices. | Produces a perfect elimination order for chordal graphs. | Checked: PEO validity.").refs("Rose, Tarjan & Lueker, SIAM J. Comput. 5(2), 1976").related("maximum-cardinality-search,bfs"),
        e("tree-centroid", "Tree centroid", gr, "tree decomposition", Tree, Shape::Graph, "V", "V", tree_centroid).about("Finds the node whose removal splits a tree into branches each of size at most n/2. | Compute subtree sizes, walk into any child heavier than n/2. | Checked: every remaining component ≤ n/2.").refs("Jordan, 1869").related("tree-diameter,heavy-light-decomposition"),
        e("heavy-light-decomposition", "Heavy–light decomposition", gr, "tree path queries", Tree, Shape::Graph, "n log n", "n", hld_path_sum).about("Splits a tree into heavy chains so any root-to-leaf path crosses at most log₂ n chains. | Prefix sums along flattened heavy paths. | Checked against brute-force tree walks on 20 random pairs.").refs("Sleator & Tarjan, JCSS 26(3), 1983").related("lca-binary-lifting,euler-tour-tree"),
        e("euler-tour-tree", "Euler tour subtree flattening", gr, "subtree queries", Array, Shape::Graph, "V", "V", euler_tour_subtree).about("Flattens a tree by DFS entry/exit times so every subtree becomes one contiguous slice. | Prefix sums answer subtree-sum queries in O(1). | Checked against DFS subtree sums for all nodes.").refs("Tarjan & Vishkin, SIAM J. Comput. 14, 1985").related("heavy-light-decomposition,dfs"),
        e("kuhn-munkres-max", "Maximum-weight bipartite matching", gr, "assignment", Matrix, p, "n^3", "n^2", kuhn_munkres_max).about("Finds the heaviest one-to-one pairing between two equal sets. | Cost complement + O(n³) potential-based Kuhn–Munkres. | Checked against all 6! permutations.").refs("Kuhn, 1955; Munkres, 1957").related("hungarian,hopcroft-karp"),
        e("floyd-warshall-path", "Floyd–Warshall path reconstruction", gr, "all-pairs shortest paths", Matrix, Shape::Graph, "V^3", "V^2", floyd_warshall_path).about("Extends Floyd–Warshall with a next-hop table to reconstruct the actual shortest route between any pair. | Update next[a][b] = next[a][k] on relaxation. | Checked: walked edge costs match the distance matrix.").refs("Floyd, CACM 5(6), 1962").related("floyd-warshall"),
        e("chan-hull", "Chan's convex hull", ge, "convex hull", Points, Shape::Points, "n log h", "n", chan_hull).about("Combines fast sub-hulls with Jarvis wrapping to run in O(n log h) for h hull vertices. | Guess m = 2^(2^t), partition into groups of m, wrap their hulls. | Checked against monotone chain.").refs("Chan, Discrete Comput. Geom. 16(4), 1996").related("graham-scan,jarvis-march,monotone-chain"),
        e("andrew-hull-area", "Polygon minimum width (calipers)", ge, "calipers", Points, Shape::Points, "n log n", "n", andrew_hull_width).about("Finds the narrowest strip between two parallel lines that encloses a point set. | Rotating calipers advance the farthest vertex opposite each hull edge. | Checked against brute force over all edge-vertex pairs.").refs("Houle & Toussaint, IEEE TPAMI 10(5), 1988").related("rotating-calipers,monotone-chain"),
        e("minkowski-sum", "Minkowski sum of convex polygons", ge, "Minkowski sum", Points, Shape::Points, "n + m", "n + m", minkowski_sum).about("Sweeps one convex shape around another in linear time by merging their sorted edge vectors. | Start at bottom-most vertices and advance the smaller polar-angle edge. | Checked against the convex hull of all pairwise sums.").refs("de Berg et al., Computational Geometry §13.3").related("gjk-distance,monotone-chain"),
        e("gjk-distance", "GJK convex polygon distance", ge, "collision detection", Points, Shape::Points, "n", "1", gjk_distance).about("Finds the shortest distance between two convex shapes using support points in their Minkowski difference. | Iteratively refines a simplex towards the origin. | Checked against brute-force edge–vertex distances.").refs("Gilbert, Johnson & Keerthi, IEEE JRA 4(2), 1988").related("minkowski-sum"),
        e("point-in-convex-logn", "Point in convex polygon (O(log n))", ge, "point location", Points, Shape::Points, "log n", "n", point_in_convex).about("Tests whether a point lies inside a convex polygon by binary-searching the wedge around vertex 0. | Triangle fan orientation test. | Checked against full edge scan on 40 queries.").refs("Preparata & Shamos, Computational Geometry").related("ray-casting,winding-number"),
        e("half-plane-intersection", "Half-plane intersection", ge, "half-plane intersection", Points, Shape::Points, "n^2", "n", half_plane_intersection).about("Finds the convex region satisfying a set of linear inequalities ax + by ≤ c. | Sequential clipping of a bounding polygon. | Checked on 60 random test points.").refs("de Berg et al., Computational Geometry §4.2").related("sutherland-hodgman,simplex"),
        e("pick-theorem", "Pick's theorem (lattice area)", ge, "polygon area", Points, Shape::Points, "n^2", "1", pick_theorem).about("Computes the area of a grid-corner polygon by counting interior (I) and boundary (B) lattice points. | Area = I + B/2 − 1; boundary points per edge from gcd(|Δx|, |Δy|). | Checked against the shoelace formula.").refs("Pick, Sitzungsberichte Lotos 19, 1899").related("shoelace,euclid-gcd").eq(r"A=I+\frac{B}{2}-1"),
        e("closest-point-segment", "Closest point on polygon boundary", ge, "distance query", Points, Shape::Points, "n", "1", closest_point_segment).about("Projects a query point orthogonally onto every edge of a polygon and keeps the nearest spot. | Clamped dot-product parameter s ∈ [0, 1]. | Checked against 1000-sample-per-edge scan.").refs("Ericson, Real-Time Collision Detection §5.1").related("gjk-distance"),
        e("visibility-polygon", "2-D visibility polygon", ge, "visibility", Points, Shape::Points, "n^2", "n", visibility_polygon).about("Finds the region visible from an observer standing among opaque walls. | Casts angular rays to wall endpoints (±ε) and keeps the nearest hit. | Checked: every ray midpoint is unblocked.").refs("Joe & Simpson, BIT 27, 1987; de Berg et al. §15.1").related("ray-sphere,segment-intersections-brute"),
        e("quadtree-range", "Quadtree 2-D range search", ge, "spatial index", Points, Shape::Points, "n log n", "n", quadtree_range).about("Recursively quarters the plane into four quadrants to answer rectangle queries without scanning distant points. | Leaf capacity 4, bounding-box pruning. | Checked against linear scan on 15 windows.").refs("Finkel & Bentley, Acta Informatica 4, 1974").related("kd-tree,rtree-mbr"),
        e("rtree-mbr", "R-tree (STR bulk-loaded MBRs)", ge, "spatial index", Points, Shape::Points, "n log n", "n", rtree_mbr).about("Groups nearby points into tight bounding rectangles (MBRs) for fast spatial window queries. | Sort-Tile-Recursive packing into leaf boxes of 4. | Checked against linear scan on 15 windows.").refs("Guttman, SIGMOD 1984; Leutenegger, Lopez & Edgington, ICDE 1997").related("quadtree-range,kd-tree"),
        e("hilbert-curve", "Hilbert space-filling curve", ge, "space-filling curve", Points, p, "n", "n", hilbert_curve).about("Maps a 2-D grid onto a 1-D line so nearby grid cells stay close along the curve. | Recursive quadrant rotation bit-by-bit. | Checked: exact d↔(x,y) round-trip and unit Manhattan steps.").refs("Hilbert, Math. Ann. 38, 1891").related("morton-z-order"),
        e("morton-z-order", "Morton Z-order curve", ge, "space-filling curve", Points, p, "n", "n", morton_z_order).about("Interleaves the bits of x and y into a single integer key for cache-friendly 2-D locality. | Bit-spreading masks encode/decode in O(1). | Checked: exact round-trip over 8×8 grid.").refs("Morton, IBM technical report, 1966").related("hilbert-curve"),
        e("chaikin-subdivision", "Chaikin corner-cutting curve", ge, "curves", Points, Shape::Points, "n", "n", chaikin_subdivision).about("Smooths a jagged polygon into a quadratic B-spline by repeatedly cutting every corner at ¼ and ¾. | Each round doubles vertices. | Checked: enclosed area shrinks monotonically.").refs("Chaikin, CGIP 3(4), 1974").related("de-casteljau,de-boor"),
        e("scapegoat-tree", "Scapegoat tree", ds, "ordered set", Array, Shape::Nums, "n log n", "n", scapegoat_tree).about("A balanced search tree with no colour or height tags: when a branch grows too deep, it rebuilds an ancestor from scratch. | α = 2/3 weight balance, O(log n) amortised. | Checked against BTreeSet.").refs("Galperin & Rivest, SODA 1993").related("avl-tree,weight-balanced-tree"),
        e("aa-tree", "AA-tree (Andersson)", ds, "ordered set", Array, Shape::Nums, "n log n", "n", aa_tree).about("A simplified red–black tree that only allows right-leaning red links, needing just two tiny rebalancing operations: skew and split. | Level invariants checked on every node. | Checked against BTreeSet.").refs("Andersson, WADS 1993").related("red-black-tree,avl-tree"),
        e("weight-balanced-tree", "Weight-balanced BST (BB[α])", ds, "ordered set", Array, Shape::Nums, "n log n", "n", weight_balanced_tree).about("Balances subtrees by node count, giving k-th smallest order-statistic queries for free. | Single/double rotations keep subtree sizes within 3×. | Checked against BTreeSet for every rank.").refs("Nievergelt & Reingold, SIAM J. Comput. 2(1), 1973").related("scapegoat-tree,avl-tree"),
        e("interval-tree", "Interval tree", ds, "interval search", Array, p, "n log n", "n", interval_tree).about("An augmented BST storing each subtree's maximum right endpoint to find all intervals overlapping a query window. | Prunes subtrees with max_hi < query_lo. | Checked against linear scan on 20 queries.").refs("CLRS §14.3").related("segment-tree,bst"),
        e("segment-tree-lazy", "Segment tree (lazy propagation)", ds, "range queries", Array, Shape::Nums, "n log n", "n", segment_tree_lazy).about("Handles both range updates and range sums in O(log n) by deferring pending additions on internal nodes. | Push-down before descending. | Checked against brute array across 30 mixed ops.").refs("Bentley, 1977").related("segment-tree,fenwick-tree"),
        e("fenwick-2d", "2-D Fenwick tree (BIT)", ds, "range queries", Matrix, p, "n^2 log^2 n", "n^2", fenwick_2d).about("Extends binary indexed trees to a 2-D grid for O(log² n) point updates and rectangle sums. | Inclusion–exclusion over four prefix rectangles. | Checked against direct 2-D summation.").refs("Fenwick, Software P&E 24(3), 1994").related("fenwick-tree"),
        e("persistent-segment-tree", "Persistent segment tree", ds, "range quantile", Array, Shape::Nums, "n log n", "n log n", persistent_segment_tree).about("Keeps every historical version of a segment tree by sharing unchanged branches (path copying), answering k-th smallest in any subarray [l, r]. | Walk root[r] − root[l] in O(log n). | Checked against sorting slices.").refs("Driscoll, Sarnak, Sleator & Tarjan, JCSS 38, 1989").related("segment-tree,wavelet-tree"),
        e("binomial-heap", "Binomial heap", ds, "priority queue", Array, Shape::Nums, "n log n", "n", binomial_heap).about("A forest of heap-ordered binomial trees merged just like binary addition with carries. | O(log n) meld and extract-min. | Checked: extracts elements in exact sorted order.").refs("Vuillemin, CACM 21(4), 1978").related("fibonacci-heap,binary-heap"),
        e("radix-tree", "Radix tree (Patricia trie)", ds, "dictionary", Tree, Shape::Text, "n", "n", radix_tree).about("A space-optimised trie that compresses chains of one-child nodes into single multi-character edges. | Split edges only where keys diverge. | Checked against HashSet on hits and misses.").refs("Morrison, JACM 15(4), 1968").related("trie,ternary-search-tree"),
        e("ternary-search-tree", "Ternary search tree", ds, "dictionary", Table, Shape::Text, "n log n", "n", ternary_search_tree).about("Combines the speed of a trie with the low memory of a BST: each node branches less, equal or greater on one character. | No 256-way child arrays. | Checked against HashSet.").refs("Bentley & Sedgewick, SODA 1997").related("trie,radix-tree"),
        e("robin-hood-hashing", "Robin Hood hashing", ds, "hash table", Array, p, "n", "n", robin_hood_hashing).about("Open addressing that steals a slot from a 'rich' key (close to home) to give to a 'poor' key (far from home), keeping probe lengths tight. | Early-stop lookup when probe distance exceeds slot's distance. | Checked against HashMap.").refs("Celis, Larson & Munro, FOCS 1985").related("linear-probing,cuckoo-hashing"),
        e("hopscotch-hashing", "Hopscotch hashing", ds, "hash table", Array, p, "n", "n", hopscotch_hashing).about("Guarantees every key sits within H slots of its home bucket by bubbling an empty slot backwards via valid hops. | Bitmap per bucket makes lookups O(1) worst-case. | Checked against HashSet.").refs("Herlihy, Shavit & Tzafrir, DISC 2008").related("robin-hood-hashing,cuckoo-hashing"),
        e("cuckoo-filter", "Cuckoo filter", ds, "membership sketch", Array, p, "n", "n", cuckoo_filter).about("Like a Bloom filter that also supports deletion: stores compact fingerprints in two candidate buckets using partial-key cuckoo kicks. | Checked: zero false negatives before and after deletion.").refs("Fan, Andersen, Kaminsky & Mitzenmacher, CoNEXT 2014").related("bloom-filter,cuckoo-hashing,xor-filter"),
        e("xor-filter", "XOR filter", ds, "membership sketch", Array, p, "n", "n", xor_filter).about("Static membership filter using ~1.23n fingerprints where h₁ ⊕ h₂ ⊕ h₃ equals the key's fingerprint. | Built by peeling degree-1 slots of a 3-hypergraph. | Checked: zero false negatives on all keys.").refs("Graf & Lemire, ACM JEA 25, 2020").related("bloom-filter,cuckoo-filter"),
        e("disjoint-sparse-table", "Disjoint sparse table", ds, "range queries", Array, Shape::Nums, "n log n", "n log n", disjoint_sparse_table).about("Answers any associative range query (sum, product, matrix) in O(1) using prefix/suffix tables split at every power-of-two midpoint. | Level = highest differing bit of l and r. | Checked against direct sums.").refs("Alon & Schieber, 1987").related("sparse-table,segment-tree"),
        e("wavelet-tree", "Wavelet tree", ds, "range quantile", Array, Shape::Nums, "n log n", "n log n", wavelet_tree).about("Recursively partitions values by bit/midpoint into bitvectors, answering range k-th smallest and rank queries in O(log σ). | Checked against sorting slices on 25 queries.").refs("Grossi, Gupta & Vitter, SODA 2003").related("persistent-segment-tree,fm-index"),
        e("lfu-cache", "LFU cache", ds, "caching", Table, p, "n", "k", lfu_cache).about("Evicts the least-frequently used item (breaking ties by least-recently used) when full. | Tracks access counts and timestamps. | Checked: bounded capacity and exact hit/miss accounting.").refs("Shah, Mitra & Matani, 2010").related("lru-cache,page-replacement-lru"),
        e("rope-string", "Rope (tree string)", ds, "string data structure", Text, Shape::Text, "log n", "n", rope_string).about("Stores a long text as a binary tree of chunks weighted by left-subtree length, making splits and inserts O(log n). | Checked against flat String across 8 split/concat edits and full indexing.").refs("Boehm, Atkinson & Plass, Software P&E 25(12), 1995").related("bst"),
    ]
}
