//! Data structures as algorithms: each runs a sequence of operations built from the input
//! numbers (insert them all, then queries) and shows the structure after each step.

use super::{e, nums_json, Entry, Frame, Input, Kind, Res, Shape, Tracer};
use modeldive_core::obj;

const NIL: usize = usize::MAX;

/// An arena binary tree used by the search trees.
#[derive(Default, Clone)]
struct T {
    k: Vec<f64>,
    l: Vec<usize>,
    r: Vec<usize>,
    x: Vec<i64>,
    root: usize,
}

impl T {
    fn new() -> T {
        T { root: NIL, ..Default::default() }
    }
    fn node(&mut self, k: f64, x: i64) -> usize {
        self.k.push(k);
        self.l.push(NIL);
        self.r.push(NIL);
        self.x.push(x);
        self.k.len() - 1
    }
    fn frame(&self, hi: &[usize], show_x: bool) -> Frame {
        let mut nodes = Vec::new();
        let mut map = vec![NIL; self.k.len()];
        let mut st = vec![(self.root, None::<usize>)];
        while let Some((u, p)) = st.pop() {
            if u == NIL {
                continue;
            }
            map[u] = nodes.len();
            nodes.push((if show_x { format!("{} ({})", self.k[u], self.x[u]) } else { self.k[u].to_string() }, p));
            let me = Some(map[u]);
            st.push((self.r[u], me));
            st.push((self.l[u], me));
        }
        Frame::Tree { nodes, hi: hi.iter().filter(|&&h| h != NIL && map[h] != NIL).map(|&h| map[h]).collect() }
    }
    fn inorder(&self) -> Vec<f64> {
        let mut out = Vec::new();
        let mut st = Vec::new();
        let mut c = self.root;
        while c != NIL || !st.is_empty() {
            while c != NIL {
                st.push(c);
                c = self.l[c];
            }
            let u = st.pop().unwrap();
            out.push(self.k[u]);
            c = self.r[u];
        }
        out
    }
    fn height(&self, u: usize) -> usize {
        if u == NIL {
            0
        } else {
            1 + self.height(self.l[u]).max(self.height(self.r[u]))
        }
    }
    fn contains(&self, k: f64, t: &mut Tracer) -> bool {
        let mut c = self.root;
        while c != NIL {
            t.cmp();
            if k == self.k[c] {
                return true;
            }
            c = if k < self.k[c] { self.l[c] } else { self.r[c] };
        }
        false
    }
    fn rot_r(&mut self, y: usize) -> usize {
        let x = self.l[y];
        self.l[y] = self.r[x];
        self.r[x] = y;
        x
    }
    fn rot_l(&mut self, x: usize) -> usize {
        let y = self.r[x];
        self.r[x] = self.l[y];
        self.l[y] = x;
        y
    }
}

fn tree_out(tr: &T, i: &Input, t: &mut Tracer) -> Res {
    let probes: Vec<f64> = i.nums.iter().map(|x| x + 0.5).chain(i.nums.iter().copied()).collect();
    let found = probes.iter().filter(|&&p| tr.contains(p, t)).count();
    Ok(obj! { "inorder" => nums_json(&tr.inorder()), "height" => tr.height(tr.root), "found" => found })
}

fn bst(i: &Input, t: &mut Tracer) -> Res {
    let mut tr = T::new();
    for &v in &i.nums {
        if tr.root == NIL {
            tr.root = tr.node(v, 0);
        } else {
            let mut c = tr.root;
            loop {
                t.cmp();
                if v == tr.k[c] {
                    break;
                }
                let go_left = v < tr.k[c];
                let nx = if go_left { tr.l[c] } else { tr.r[c] };
                if nx == NIL {
                    let n = tr.node(v, 0);
                    if go_left {
                        tr.l[c] = n;
                    } else {
                        tr.r[c] = n;
                    }
                    break;
                }
                c = nx;
            }
        }
        let f = tr.frame(&[tr.k.len() - 1], false);
        t.step(format!("insert {v}"), f);
    }
    tree_out(&tr, i, t)
}

fn avl_h(tr: &T, u: usize) -> i64 {
    if u == NIL {
        0
    } else {
        tr.x[u]
    }
}

fn avl_fix(tr: &mut T, u: usize) {
    tr.x[u] = 1 + avl_h(tr, tr.l[u]).max(avl_h(tr, tr.r[u]));
}

fn avl_ins(tr: &mut T, u: usize, v: f64, t: &mut Tracer) -> usize {
    if u == NIL {
        return tr.node(v, 1);
    }
    t.cmp();
    if v == tr.k[u] {
        return u;
    }
    if v < tr.k[u] {
        let c = avl_ins(tr, tr.l[u], v, t);
        tr.l[u] = c;
    } else {
        let c = avl_ins(tr, tr.r[u], v, t);
        tr.r[u] = c;
    }
    avl_fix(tr, u);
    let bal = avl_h(tr, tr.l[u]) - avl_h(tr, tr.r[u]);
    if bal > 1 {
        if v > tr.k[tr.l[u]] {
            let l = tr.rot_l(tr.l[u]);
            tr.l[u] = l;
            avl_fix(tr, tr.l[l]);
            avl_fix(tr, l);
        }
        let n = tr.rot_r(u);
        avl_fix(tr, u);
        avl_fix(tr, n);
        t.swap();
        return n;
    }
    if bal < -1 {
        if v < tr.k[tr.r[u]] {
            let r = tr.rot_r(tr.r[u]);
            tr.r[u] = r;
            avl_fix(tr, tr.r[r]);
            avl_fix(tr, r);
        }
        let n = tr.rot_l(u);
        avl_fix(tr, u);
        avl_fix(tr, n);
        t.swap();
        return n;
    }
    u
}

fn avl(i: &Input, t: &mut Tracer) -> Res {
    let mut tr = T::new();
    for &v in &i.nums {
        tr.root = { let r0 = tr.root; avl_ins(&mut tr, r0, v, t) };
        let f = tr.frame(&[tr.k.len() - 1], true);
        t.step(format!("insert {v} (heights shown)"), f);
    }
    tree_out(&tr, i, t)
}

// Left-leaning red–black tree: x = 1 red, 0 black.
fn red(tr: &T, u: usize) -> bool {
    u != NIL && tr.x[u] == 1
}

fn llrb_ins(tr: &mut T, u: usize, v: f64, t: &mut Tracer) -> usize {
    if u == NIL {
        return tr.node(v, 1);
    }
    t.cmp();
    if v < tr.k[u] {
        let c = llrb_ins(tr, tr.l[u], v, t);
        tr.l[u] = c;
    } else if v > tr.k[u] {
        let c = llrb_ins(tr, tr.r[u], v, t);
        tr.r[u] = c;
    }
    let mut h = u;
    if red(tr, tr.r[h]) && !red(tr, tr.l[h]) {
        let n = tr.rot_l(h);
        tr.x[n] = tr.x[h];
        tr.x[h] = 1;
        h = n;
        t.swap();
    }
    if red(tr, tr.l[h]) && red(tr, tr.l[tr.l[h]]) {
        let n = tr.rot_r(h);
        tr.x[n] = tr.x[h];
        tr.x[h] = 1;
        h = n;
        t.swap();
    }
    if red(tr, tr.l[h]) && red(tr, tr.r[h]) {
        tr.x[h] = 1 - tr.x[h];
        let (l, r) = (tr.l[h], tr.r[h]);
        tr.x[l] = 0;
        tr.x[r] = 0;
    }
    h
}

fn red_black(i: &Input, t: &mut Tracer) -> Res {
    let mut tr = T::new();
    for &v in &i.nums {
        tr.root = { let r0 = tr.root; llrb_ins(&mut tr, r0, v, t) };
        let r = tr.root;
        tr.x[r] = 0;
        let f = tr.frame(&[tr.k.len() - 1], true);
        t.step(format!("insert {v} (1 = red)"), f);
    }
    // Black height must be equal on every path.
    fn bh(tr: &T, u: usize) -> Option<usize> {
        if u == NIL {
            return Some(1);
        }
        let (a, b) = (bh(tr, tr.l[u])?, bh(tr, tr.r[u])?);
        if a != b || (red(tr, u) && (red(tr, tr.l[u]) || red(tr, tr.r[u]))) {
            return None;
        }
        Some(a + if red(tr, u) { 0 } else { 1 })
    }
    let mut o = tree_out(&tr, i, t)?;
    o.insert("valid", bh(&tr, tr.root).is_some());
    Ok(o)
}

fn treap_ins(tr: &mut T, u: usize, v: f64, pr: i64, t: &mut Tracer) -> usize {
    if u == NIL {
        return tr.node(v, pr);
    }
    t.cmp();
    if v == tr.k[u] {
        return u;
    }
    if v < tr.k[u] {
        let c = treap_ins(tr, tr.l[u], v, pr, t);
        tr.l[u] = c;
        if tr.x[c] > tr.x[u] {
            t.swap();
            return tr.rot_r(u);
        }
    } else {
        let c = treap_ins(tr, tr.r[u], v, pr, t);
        tr.r[u] = c;
        if tr.x[c] > tr.x[u] {
            t.swap();
            return tr.rot_l(u);
        }
    }
    u
}

fn treap(i: &Input, t: &mut Tracer) -> Res {
    let mut tr = T::new();
    let mut rng = super::Rng(i.seed ^ 0x7ea9);
    for &v in &i.nums {
        let p = (rng.next() % 1000) as i64;
        tr.root = { let r0 = tr.root; treap_ins(&mut tr, r0, v, p, t) };
        let f = tr.frame(&[], true);
        t.step(format!("insert {v} with priority {p}"), f);
    }
    // Heap order on priorities.
    let ok = (0..tr.k.len()).all(|u| [tr.l[u], tr.r[u]].iter().all(|&c| c == NIL || tr.x[c] <= tr.x[u]));
    let mut o = tree_out(&tr, i, t)?;
    o.insert("valid", ok);
    Ok(o)
}

fn splay_rec(tr: &mut T, u: usize, v: f64, t: &mut Tracer) -> usize {
    if u == NIL || tr.k[u] == v {
        return u;
    }
    t.cmp();
    if v < tr.k[u] {
        let l = tr.l[u];
        if l == NIL {
            return u;
        }
        if v < tr.k[l] {
            let ll = splay_rec(tr, tr.l[l], v, t);
            tr.l[l] = ll;
            let u2 = tr.rot_r(u);
            return if tr.l[u2] == NIL { u2 } else { tr.rot_r(u2) };
        } else if v > tr.k[l] {
            let lr = splay_rec(tr, tr.r[l], v, t);
            tr.r[l] = lr;
            if tr.r[l] != NIL {
                let nl = tr.rot_l(l);
                tr.l[u] = nl;
            }
        }
        if tr.l[u] == NIL {
            u
        } else {
            tr.rot_r(u)
        }
    } else {
        let r = tr.r[u];
        if r == NIL {
            return u;
        }
        if v > tr.k[r] {
            let rr = splay_rec(tr, tr.r[r], v, t);
            tr.r[r] = rr;
            let u2 = tr.rot_l(u);
            return if tr.r[u2] == NIL { u2 } else { tr.rot_l(u2) };
        } else if v < tr.k[r] {
            let rl = splay_rec(tr, tr.l[r], v, t);
            tr.l[r] = rl;
            if tr.l[r] != NIL {
                let nr = tr.rot_r(r);
                tr.r[u] = nr;
            }
        }
        if tr.r[u] == NIL {
            u
        } else {
            tr.rot_l(u)
        }
    }
}

fn splay(i: &Input, t: &mut Tracer) -> Res {
    let mut tr = T::new();
    for &v in &i.nums {
        if tr.root == NIL {
            tr.root = tr.node(v, 0);
        } else {
            let r = { let r0 = tr.root; splay_rec(&mut tr, r0, v, t) };
            tr.root = r;
            if tr.k[r] != v {
                let n = tr.node(v, 0);
                if v < tr.k[r] {
                    tr.r[n] = r;
                    tr.l[n] = tr.l[r];
                    tr.l[r] = NIL;
                } else {
                    tr.l[n] = r;
                    tr.r[n] = tr.r[r];
                    tr.r[r] = NIL;
                }
                tr.root = n;
            }
        }
        let f = tr.frame(&[tr.root], false);
        t.step(format!("insert {v}: it is splayed to the root"), f);
    }
    let root_is_last = i.nums.last().map(|&v| tr.root != NIL && tr.k[tr.root] == v).unwrap_or(true);
    let mut o = tree_out(&tr, i, t)?;
    o.insert("last_at_root", root_is_last);
    Ok(o)
}

fn btree(i: &Input, t: &mut Tracer) -> Res {
    // B-tree of minimum degree `t` (default 2: a 2-3-4 tree), CLRS insertion with pre-emptive splits.
    let md = (i.p("degree", 2.0) as usize).max(2);
    #[derive(Clone)]
    struct N {
        keys: Vec<f64>,
        kids: Vec<usize>,
    }
    let mut ns: Vec<N> = vec![N { keys: vec![], kids: vec![] }];
    let mut root = 0;
    let frame = |ns: &Vec<N>, root: usize| {
        let mut nodes = Vec::new();
        let mut st = vec![(root, None)];
        while let Some((u, p)) = st.pop() {
            let me = nodes.len();
            nodes.push((ns[u].keys.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(" | "), p));
            for &c in ns[u].kids.iter().rev() {
                st.push((c, Some(me)));
            }
        }
        Frame::Tree { nodes, hi: vec![] }
    };
    fn split(ns: &mut Vec<N>, x: usize, k: usize, md: usize) {
        let y = ns[x].kids[k];
        let mid = ns[y].keys[md - 1];
        let z = N { keys: ns[y].keys[md..].to_vec(), kids: if ns[y].kids.is_empty() { vec![] } else { ns[y].kids[md..].to_vec() } };
        ns[y].keys.truncate(md - 1);
        if !ns[y].kids.is_empty() {
            ns[y].kids.truncate(md);
        }
        ns.push(z);
        let zi = ns.len() - 1;
        ns[x].keys.insert(k, mid);
        ns[x].kids.insert(k + 1, zi);
    }
    for &v in &i.nums {
        // Skip duplicates.
        let mut c = root;
        let mut dup = false;
        loop {
            if ns[c].keys.contains(&v) {
                dup = true;
                break;
            }
            if ns[c].kids.is_empty() {
                break;
            }
            let k = ns[c].keys.iter().filter(|&&x| x < v).count();
            c = ns[c].kids[k];
        }
        if dup {
            continue;
        }
        if ns[root].keys.len() == 2 * md - 1 {
            ns.push(N { keys: vec![], kids: vec![root] });
            root = ns.len() - 1;
            split(&mut ns, root, 0, md);
            t.swap();
        }
        let mut x = root;
        loop {
            t.cmp();
            let k = ns[x].keys.iter().filter(|&&y| y < v).count();
            if ns[x].kids.is_empty() {
                ns[x].keys.insert(k, v);
                break;
            }
            let mut k = k;
            if ns[ns[x].kids[k]].keys.len() == 2 * md - 1 {
                split(&mut ns, x, k, md);
                t.swap();
                if v > ns[x].keys[k] {
                    k += 1;
                }
            }
            x = ns[x].kids[k];
        }
        t.step(format!("insert {v}"), frame(&ns, root));
    }
    let mut ino = Vec::new();
    fn walk(ns: &[N], u: usize, out: &mut Vec<f64>) {
        for k in 0..ns[u].keys.len() {
            if !ns[u].kids.is_empty() {
                walk(ns, ns[u].kids[k], out);
            }
            out.push(ns[u].keys[k]);
        }
        if !ns[u].kids.is_empty() {
            walk(ns, ns[u].kids[ns[u].keys.len()], out);
        }
    }
    walk(&ns, root, &mut ino);
    // All leaves at the same depth.
    fn depths(ns: &[N], u: usize, d: usize, out: &mut Vec<usize>) {
        if ns[u].kids.is_empty() {
            out.push(d);
        }
        for &c in &ns[u].kids {
            depths(ns, c, d + 1, out);
        }
    }
    let mut ds = Vec::new();
    depths(&ns, root, 0, &mut ds);
    Ok(obj! { "inorder" => nums_json(&ino), "height" => ds.first().copied().unwrap_or(0) + 1, "valid" => ds.iter().all(|&d| d == ds[0]) })
}

fn skip_list(i: &Input, t: &mut Tracer) -> Res {
    const L: usize = 16;
    let mut rng = super::Rng(i.seed ^ 0x5c1);
    // Node 0 is the head.
    let mut key = vec![f64::NEG_INFINITY];
    let mut next: Vec<[usize; L]> = vec![[NIL; L]];
    let mut level = 1;
    for &v in &i.nums {
        let mut upd = [0usize; L];
        let mut x = 0;
        for lv in (0..level).rev() {
            while next[x][lv] != NIL && {
                t.cmp();
                key[next[x][lv]] < v
            } {
                x = next[x][lv];
            }
            upd[lv] = x;
        }
        let n0 = next[x][0];
        if n0 != NIL && key[n0] == v {
            continue;
        }
        let mut lv = 1;
        while lv < L && rng.next() & 1 == 1 {
            lv += 1;
        }
        if lv > level {
            for u in upd.iter_mut().take(lv).skip(level) {
                *u = 0;
            }
            level = lv;
        }
        key.push(v);
        next.push([NIL; L]);
        let n = key.len() - 1;
        for k in 0..lv {
            next[n][k] = next[upd[k]][k];
            next[upd[k]][k] = n;
            t.write();
        }
        // Frame: grid of levels × nodes in order.
        let mut order = Vec::new();
        let mut c = next[0][0];
        while c != NIL {
            order.push(c);
            c = next[c][0];
        }
        let w = order.len();
        let mut g = vec![0.0; w * level];
        for (col, &u) in order.iter().enumerate() {
            for lv in 0..level {
                let has = lv == 0 || {
                    let mut c = next[0][lv];
                    let mut f = false;
                    while c != NIL {
                        if c == u {
                            f = true;
                            break;
                        }
                        c = next[c][lv];
                    }
                    f
                };
                if has {
                    g[(level - 1 - lv) * w + col] = key[u];
                }
            }
        }
        t.lazy(|| format!("insert {v} at height {lv}"), || Frame::Grid { w, h: level, v: g, hi: vec![] });
    }
    let mut out = Vec::new();
    let mut c = next[0][0];
    while c != NIL {
        out.push(key[c]);
        c = next[c][0];
    }
    Ok(obj! { "inorder" => nums_json(&out), "levels" => level })
}

// ---------- heaps ----------

fn heap_frame(h: &[f64], hi: &[usize], d: usize) -> Frame {
    Frame::Tree { nodes: h.iter().enumerate().map(|(k, v)| (v.to_string(), if k == 0 { None } else { Some((k - 1) / d) })).collect(), hi: hi.to_vec() }
}

fn dheap(i: &Input, t: &mut Tracer, d: usize) -> Res {
    let mut h: Vec<f64> = Vec::new();
    for &v in &i.nums {
        h.push(v);
        let mut c = h.len() - 1;
        while c > 0 && {
            t.cmp();
            h[(c - 1) / d] > h[c]
        } {
            h.swap(c, (c - 1) / d);
            t.swap();
            c = (c - 1) / d;
        }
        t.step(format!("push {v}"), heap_frame(&h, &[c], d));
    }
    let mut out = Vec::new();
    while !h.is_empty() {
        let last = h.len() - 1;
        h.swap(0, last);
        out.push(h.pop().unwrap());
        let mut c = 0;
        loop {
            let mut m = c;
            for k in 1..=d {
                let ch = d * c + k;
                if ch < h.len() && {
                    t.cmp();
                    h[ch] < h[m]
                } {
                    m = ch;
                }
            }
            if m == c {
                break;
            }
            h.swap(c, m);
            t.swap();
            c = m;
        }
        let o = *out.last().unwrap();
        t.step(format!("pop {o}"), heap_frame(&h, &[0], d));
    }
    Ok(obj! { "popped" => nums_json(&out) })
}

fn binary_heap(i: &Input, t: &mut Tracer) -> Res {
    dheap(i, t, 2)
}
fn dary_heap(i: &Input, t: &mut Tracer) -> Res {
    dheap(i, t, (i.p("d", 4.0) as usize).max(2))
}

/// Meldable heaps on an arena: leftist (x = rank), skew (no rank), pairing (children lists).
fn leftist_merge(tr: &mut T, a: usize, b: usize, skew: bool, t: &mut Tracer) -> usize {
    if a == NIL {
        return b;
    }
    if b == NIL {
        return a;
    }
    t.cmp();
    let (a, b) = if tr.k[b] < tr.k[a] { (b, a) } else { (a, b) };
    let m = leftist_merge(tr, tr.r[a], b, skew, t);
    tr.r[a] = m;
    let rank = |tr: &T, u: usize| if u == NIL { 0 } else { tr.x[u] };
    if skew || rank(tr, tr.l[a]) < rank(tr, tr.r[a]) {
        let (l, r) = (tr.l[a], tr.r[a]);
        tr.l[a] = r;
        tr.r[a] = l;
        t.swap();
    }
    tr.x[a] = rank(tr, tr.r[a]) + 1;
    a
}

fn meld_heap(i: &Input, t: &mut Tracer, skew: bool) -> Res {
    let mut tr = T::new();
    for &v in &i.nums {
        let n = tr.node(v, 1);
        tr.root = { let r0 = tr.root; leftist_merge(&mut tr, r0, n, skew, t) };
        let f = tr.frame(&[n], !skew);
        t.step(format!("push {v}"), f);
    }
    let mut out = Vec::new();
    while tr.root != NIL {
        let r = tr.root;
        out.push(tr.k[r]);
        let (a, b) = (tr.l[r], tr.r[r]);
        tr.root = leftist_merge(&mut tr, a, b, skew, t);
        let f = tr.frame(&[], !skew);
        t.step(format!("pop {}", tr.k[r]), f);
    }
    Ok(obj! { "popped" => nums_json(&out) })
}

fn leftist(i: &Input, t: &mut Tracer) -> Res {
    meld_heap(i, t, false)
}
fn skew_heap(i: &Input, t: &mut Tracer) -> Res {
    meld_heap(i, t, true)
}

fn pairing_heap(i: &Input, t: &mut Tracer) -> Res {
    // Arena: key, first child (l), next sibling (r).
    let mut tr = T::new();
    fn meld(tr: &mut T, a: usize, b: usize, t: &mut Tracer) -> usize {
        if a == NIL {
            return b;
        }
        if b == NIL {
            return a;
        }
        t.cmp();
        let (a, b) = if tr.k[b] < tr.k[a] { (b, a) } else { (a, b) };
        tr.r[b] = tr.l[a];
        tr.l[a] = b;
        a
    }
    let frame = |tr: &T| {
        let mut nodes = Vec::new();
        let mut st = vec![(tr.root, None)];
        while let Some((u, p)) = st.pop() {
            if u == NIL {
                continue;
            }
            let me = nodes.len();
            nodes.push((tr.k[u].to_string(), p));
            let mut c = tr.l[u];
            while c != NIL {
                st.push((c, Some(me)));
                c = tr.r[c];
            }
        }
        Frame::Tree { nodes, hi: vec![] }
    };
    for &v in &i.nums {
        let n = tr.node(v, 0);
        tr.root = { let r0 = tr.root; meld(&mut tr, r0, n, t) };
        t.step(format!("push {v}"), frame(&tr));
    }
    let mut out = Vec::new();
    while tr.root != NIL {
        let r = tr.root;
        out.push(tr.k[r]);
        // Two-pass pairing of the children.
        let mut kids = Vec::new();
        let mut c = tr.l[r];
        while c != NIL {
            let nx = tr.r[c];
            tr.r[c] = NIL;
            kids.push(c);
            c = nx;
        }
        let mut paired = Vec::new();
        for ch in kids.chunks(2) {
            let m = if ch.len() == 2 { meld(&mut tr, ch[0], ch[1], t) } else { ch[0] };
            paired.push(m);
        }
        let mut acc = NIL;
        for &p in paired.iter().rev() {
            acc = meld(&mut tr, acc, p, t);
        }
        tr.root = acc;
        t.step(format!("pop {}", tr.k[r]), frame(&tr));
    }
    Ok(obj! { "popped" => nums_json(&out) })
}

// ---------- tries, sets, sketches ----------

fn trie(i: &Input, t: &mut Tracer) -> Res {
    let words: Vec<String> = if i.words.is_empty() { i.text.split_whitespace().map(String::from).collect() } else { i.words.clone() };
    let mut ch: Vec<Vec<(char, usize)>> = vec![Vec::new()];
    let mut end = vec![false];
    let mut label = vec![String::from("·")];
    let mut parent = vec![None];
    for w in &words {
        let mut u = 0;
        for c in w.chars() {
            t.cmp();
            u = match ch[u].iter().find(|x| x.0 == c) {
                Some(&(_, v)) => v,
                None => {
                    ch.push(Vec::new());
                    end.push(false);
                    label.push(c.to_string());
                    parent.push(Some(u));
                    let v = ch.len() - 1;
                    ch[u].push((c, v));
                    v
                }
            };
        }
        end[u] = true;
        t.lazy(|| format!("insert {w}"), || Frame::Tree { nodes: label.iter().zip(&parent).zip(&end).map(|((l, p), e)| (if *e { format!("{l}•") } else { l.clone() }, *p)).collect(), hi: vec![u] });
    }
    let find = |w: &str| {
        let mut u = 0;
        for c in w.chars() {
            match ch[u].iter().find(|x| x.0 == c) {
                Some(&(_, v)) => u = v,
                None => return (false, false),
            }
        }
        (true, end[u])
    };
    let prefix = i.pat.clone();
    let (pre, _) = find(&prefix);
    let count_prefix = words.iter().filter(|w| w.starts_with(&prefix)).collect::<std::collections::HashSet<_>>().len();
    Ok(obj! { "nodes" => ch.len(), "has_prefix" => pre, "words_with_prefix" => if pre { count_prefix } else { 0 }, "all_found" => words.iter().all(|w| find(w).1) })
}

fn union_find(i: &Input, t: &mut Tracer) -> Res {
    // Pairs of numbers are unions; then count sets among 0..n.
    let n = i.nums.iter().map(|&x| x.abs() as usize).max().map(|m| m + 1).unwrap_or(1).min(100_000);
    let mut d = super::graph::Dsu::new(n);
    for p in i.nums.chunks(2) {
        if p.len() == 2 {
            let (a, b) = (p[0].abs() as usize % n, p[1].abs() as usize % n);
            t.op(1);
            d.union(a, b);
            let parents: Vec<(String, Option<usize>)> = (0..n.min(64)).map(|v| (v.to_string(), if d.p[v] == v { None } else { Some(d.p[v]) })).collect();
            t.lazy(|| format!("union {a} and {b}"), || Frame::Tree { nodes: parents, hi: vec![a.min(63), b.min(63)] });
        }
    }
    let sets = (0..n).filter(|&v| d.find(v) == v).count();
    Ok(obj! { "elements" => n, "sets" => sets })
}

fn bloom(i: &Input, t: &mut Tracer) -> Res {
    let m = (i.p("bits", 256.0) as usize).max(8);
    let k = (i.p("hashes", 3.0) as usize).max(1);
    let mut bitsv = vec![0u8; m];
    let h = |x: f64, j: usize| {
        let mut z = x.to_bits() ^ (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % m as u64) as usize
    };
    for &v in &i.nums {
        let pos: Vec<usize> = (0..k).map(|j| h(v, j)).collect();
        for &p in &pos {
            bitsv[p] = 1;
            t.write();
        }
        t.lazy(|| format!("add {v}"), || Frame::Bits { bytes: bitsv.clone(), hi: pos });
    }
    let has = |x: f64| (0..k).all(|j| bitsv[h(x, j)] == 1);
    let set: std::collections::HashSet<u64> = i.nums.iter().map(|x| x.to_bits()).collect();
    let false_neg = i.nums.iter().filter(|&&x| !has(x)).count();
    let probes: Vec<f64> = (0..1000).map(|j| 1e6 + j as f64 + 0.5).filter(|x| !set.contains(&x.to_bits())).collect();
    let fp = probes.iter().filter(|&&x| has(x)).count() as f64 / probes.len() as f64;
    let nn = set.len() as f64;
    let expected = (1.0 - (-(k as f64) * nn / m as f64).exp()).powi(k as i32);
    Ok(obj! { "false_negatives" => false_neg, "false_positive_rate" => fp, "expected_rate" => expected })
}

fn count_min(i: &Input, t: &mut Tracer) -> Res {
    let (w, d) = ((i.p("width", 32.0) as usize).max(1), (i.p("depth", 4.0) as usize).max(1));
    let mut c = vec![0.0; w * d];
    let h = |x: f64, j: usize| {
        let mut z = x.to_bits().wrapping_add((j as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        ((z ^ (z >> 29)) % w as u64) as usize
    };
    for &v in &i.nums {
        for j in 0..d {
            c[j * w + h(v, j)] += 1.0;
            t.write();
        }
        t.lazy(|| format!("count {v}"), || Frame::Grid { w, h: d, v: c.clone(), hi: (0..d).map(|j| j * w + h(v, j)).collect() });
    }
    let est = |x: f64| (0..d).map(|j| c[j * w + h(x, j)]).fold(f64::INFINITY, f64::min);
    let mut over = 0.0;
    let mut never_under = true;
    let mut seen = std::collections::HashSet::new();
    for &v in &i.nums {
        if seen.insert(v.to_bits()) {
            let truth = i.nums.iter().filter(|&&x| x == v).count() as f64;
            let e = est(v);
            never_under &= e >= truth;
            over += e - truth;
        }
    }
    Ok(obj! { "never_underestimates" => never_under, "mean_overestimate" => over / seen.len().max(1) as f64 })
}

fn hyperloglog(i: &Input, t: &mut Tracer) -> Res {
    let b = (i.p("bits", 6.0) as u32).clamp(4, 16);
    let m = 1usize << b;
    let mut reg = vec![0u8; m];
    for &v in &i.nums {
        let mut z = v.to_bits().wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let idx = (z >> (64 - b)) as usize;
        let rest = z << b;
        let rho = (rest.leading_zeros() + 1).min(64 - b + 1) as u8;
        if rho > reg[idx] {
            reg[idx] = rho;
            t.write();
        }
        t.op(1);
        t.lazy(|| format!("add {v}"), || Frame::Bits { bytes: reg.clone(), hi: vec![idx] });
    }
    let alpha = match m {
        16 => 0.673,
        32 => 0.697,
        64 => 0.709,
        _ => 0.7213 / (1.0 + 1.079 / m as f64),
    };
    let z: f64 = reg.iter().map(|&r| 2f64.powi(-(r as i32))).sum();
    let mut est = alpha * (m * m) as f64 / z;
    let zeros = reg.iter().filter(|&&r| r == 0).count();
    if est <= 2.5 * m as f64 && zeros > 0 {
        est = m as f64 * (m as f64 / zeros as f64).ln();
    }
    let truth = i.nums.iter().map(|x| x.to_bits()).collect::<std::collections::HashSet<_>>().len();
    Ok(obj! { "estimate" => est, "distinct" => truth, "standard_error" => 1.04 / (m as f64).sqrt() })
}

// ---------- range queries ----------

fn queries(i: &Input) -> Vec<(usize, usize)> {
    let n = i.nums.len();
    let mut r = super::Rng(i.seed ^ 0x9e);
    (0..n.clamp(1, 50)).map(|_| {
        let (a, b) = (r.below(n.max(1)), r.below(n.max(1)));
        (a.min(b), a.max(b))
    }).collect()
}

fn segment_tree(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    let n = v.len().max(1);
    let size = n.next_power_of_two();
    let mut st = vec![0.0; 2 * size];
    for (k, &x) in v.iter().enumerate() {
        st[size + k] = x;
    }
    for k in (1..size).rev() {
        st[k] = st[2 * k] + st[2 * k + 1];
        t.op(1);
    }
    let frame = |st: &[f64], hi: Vec<usize>| Frame::Tree { nodes: (1..2 * size).map(|k| (st[k].to_string(), if k == 1 { None } else { Some(k / 2 - 1) })).collect(), hi: hi.into_iter().map(|h| h - 1).collect() };
    t.step("built", frame(&st, vec![]));
    let mut ans = Vec::new();
    for (a, b) in queries(i) {
        let (mut l, mut r) = (a + size, b + size + 1);
        let mut s = 0.0;
        let mut used = Vec::new();
        while l < r {
            if l & 1 == 1 {
                s += st[l];
                used.push(l);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                s += st[r];
                used.push(r);
            }
            l /= 2;
            r /= 2;
            t.op(1);
        }
        ans.push(s);
        t.step(format!("sum of [{a}, {b}] = {s}"), frame(&st, used));
    }
    Ok(obj! { "sums" => nums_json(&ans) })
}

fn fenwick(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    let n = v.len();
    let mut f = vec![0.0; n + 1];
    for (k, &x) in v.iter().enumerate() {
        let mut j = k + 1;
        while j <= n {
            f[j] += x;
            j += j & j.wrapping_neg();
            t.op(1);
        }
        t.lazy(|| format!("add a[{k}]"), || Frame::arr(&f[1..], &[k], &[]));
    }
    let pre = |mut j: usize, t: &mut Tracer| {
        let mut s = 0.0;
        while j > 0 {
            s += f[j];
            j -= j & j.wrapping_neg();
            t.op(1);
        }
        s
    };
    let ans: Vec<f64> = queries(i).into_iter().map(|(a, b)| pre(b + 1, t) - pre(a, t)).collect();
    Ok(obj! { "sums" => nums_json(&ans) })
}

fn sparse_table(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    let n = v.len().max(1);
    let lg = (usize::BITS - n.leading_zeros()) as usize;
    let mut sp = vec![v.clone()];
    for k in 1..lg {
        let prev = &sp[k - 1];
        let row: Vec<f64> = (0..n.saturating_sub((1 << k) - 1)).map(|j| prev[j].min(prev[j + (1 << (k - 1))])).collect();
        t.op(row.len() as u64);
        t.lazy(|| format!("minimums of blocks of {}", 1 << k), || Frame::arr(&row, &[], &[]));
        sp.push(row);
    }
    let ans: Vec<f64> = queries(i).into_iter().filter(|_| !v.is_empty()).map(|(a, b)| {
        let k = (usize::BITS - (b - a + 1).leading_zeros() - 1) as usize;
        t.op(1);
        sp[k][a].min(sp[k][b + 1 - (1 << k)])
    }).collect();
    Ok(obj! { "minimums" => nums_json(&ans) })
}

fn sqrt_decomp(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    let n = v.len();
    let b = ((n as f64).sqrt() as usize).max(1);
    let blocks: Vec<f64> = v.chunks(b).map(|c| c.iter().sum()).collect();
    t.op(n as u64);
    t.step("block sums", Frame::arr(&blocks, &[], &[]));
    let ans: Vec<f64> = queries(i).into_iter().filter(|_| n > 0).map(|(a, bb)| {
        let mut s = 0.0;
        let mut k = a;
        while k <= bb {
            if k % b == 0 && k + b - 1 <= bb {
                s += blocks[k / b];
                k += b;
            } else {
                s += v[k];
                k += 1;
            }
            t.op(1);
        }
        s
    }).collect();
    Ok(obj! { "sums" => nums_json(&ans) })
}

fn monotonic_queue(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    let w = (i.p("window", 3.0) as usize).max(1);
    let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let mut out = Vec::new();
    for k in 0..v.len() {
        while let Some(&b) = dq.back() {
            t.cmp();
            if v[b] <= v[k] {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back(k);
        if dq[0] + w <= k {
            dq.pop_front();
        }
        if k + 1 >= w {
            out.push(v[dq[0]]);
        }
        t.lazy(|| format!("window ending at {k}"), || Frame::Array { v: v.clone(), hi: dq.iter().copied().collect(), sel: vec![dq[0]], range: Some(((k + 1).saturating_sub(w), k + 1)) });
    }
    Ok(obj! { "maximums" => nums_json(&out) })
}

// ---------- caches and hashing ----------

fn lru(i: &Input, t: &mut Tracer) -> Res {
    let cap = (i.p("capacity", 4.0) as usize).max(1);
    // Hash map + doubly linked list (as index arrays).
    let mut map: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let (mut key, mut prev, mut next): (Vec<f64>, Vec<usize>, Vec<usize>) = (vec![0.0], vec![0], vec![0]);
    let (mut hits, mut misses) = (0, 0);
    let mut free = Vec::new();
    for &v in &i.nums {
        t.op(1);
        let unlink = |prev: &mut Vec<usize>, next: &mut Vec<usize>, n: usize| {
            let (p, q) = (prev[n], next[n]);
            next[p] = q;
            prev[q] = p;
        };
        let push_front = |prev: &mut Vec<usize>, next: &mut Vec<usize>, n: usize| {
            let f = next[0];
            next[n] = f;
            prev[n] = 0;
            prev[f] = n;
            next[0] = n;
        };
        if let Some(&n) = map.get(&v.to_bits()) {
            hits += 1;
            unlink(&mut prev, &mut next, n);
            push_front(&mut prev, &mut next, n);
        } else {
            misses += 1;
            if map.len() == cap {
                let last = prev[0];
                unlink(&mut prev, &mut next, last);
                map.remove(&key[last].to_bits());
                free.push(last);
            }
            let n = match free.pop() {
                Some(n) => {
                    key[n] = v;
                    n
                }
                None => {
                    key.push(v);
                    prev.push(0);
                    next.push(0);
                    key.len() - 1
                }
            };
            map.insert(v.to_bits(), n);
            push_front(&mut prev, &mut next, n);
        }
        let mut order = Vec::new();
        let mut c = next[0];
        while c != 0 {
            order.push(key[c]);
            c = next[c];
        }
        t.lazy(|| format!("access {v}: {hits} hits, {misses} misses"), || Frame::arr(&order, &[0], &[]));
    }
    Ok(obj! { "hits" => hits, "misses" => misses })
}

fn hkey(x: f64, m: usize) -> usize {
    let mut z = x.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z ^= z >> 29;
    (z % m as u64) as usize
}

fn chaining(i: &Input, t: &mut Tracer) -> Res {
    let m = (i.p("buckets", 8.0) as usize).max(1);
    let mut b: Vec<Vec<f64>> = vec![Vec::new(); m];
    for &v in &i.nums {
        let h = hkey(v, m);
        t.op(1);
        if !b[h].iter().any(|&x| {
            t.cmp();
            x == v
        }) {
            b[h].push(v);
        }
        t.lazy(|| format!("insert {v} into bucket {h}"), || Frame::Table { rows: b.iter().enumerate().map(|(k, c)| (k.to_string(), c.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" → "))).collect(), hi: vec![h] });
    }
    let found = i.nums.iter().all(|&v| b[hkey(v, m)].contains(&v));
    Ok(obj! { "stored" => b.iter().map(Vec::len).sum::<usize>(), "longest_chain" => b.iter().map(Vec::len).max().unwrap_or(0), "all_found" => found })
}

fn linear_probing(i: &Input, t: &mut Tracer) -> Res {
    let distinct = i.nums.iter().map(|x| x.to_bits()).collect::<std::collections::HashSet<_>>().len();
    let m = (distinct * 2).max(8);
    let mut tab: Vec<Option<f64>> = vec![None; m];
    let mut probes = 0;
    for &v in &i.nums {
        let mut h = hkey(v, m);
        loop {
            t.cmp();
            probes += 1;
            match tab[h] {
                None => {
                    tab[h] = Some(v);
                    break;
                }
                Some(x) if x == v => break,
                _ => h = (h + 1) % m,
            }
        }
        t.lazy(|| format!("insert {v} at {h}"), || Frame::Table { rows: tab.iter().enumerate().map(|(k, c)| (k.to_string(), c.map(|x| x.to_string()).unwrap_or_default())).collect(), hi: vec![h] });
    }
    let find = |v: f64| {
        let mut h = hkey(v, m);
        while let Some(x) = tab[h] {
            if x == v {
                return true;
            }
            h = (h + 1) % m;
        }
        false
    };
    Ok(obj! { "stored" => tab.iter().filter(|x| x.is_some()).count(), "probes" => probes, "all_found" => i.nums.iter().all(|&v| find(v)) })
}

fn cuckoo(i: &Input, t: &mut Tracer) -> Res {
    let distinct: Vec<f64> = {
        let mut s = std::collections::HashSet::new();
        i.nums.iter().copied().filter(|x| s.insert(x.to_bits())).collect()
    };
    let mut m = (distinct.len() * 2 + 4).max(8);
    let h2 = |x: f64, m: usize| {
        let mut z = x.to_bits().wrapping_add(0x632B_E59B_D9B4_E019);
        z = (z ^ (z >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        ((z ^ (z >> 33)) % m as u64) as usize
    };
    let mut rehashes = 0;
    'again: loop {
        let mut a: Vec<Option<f64>> = vec![None; m];
        let mut b: Vec<Option<f64>> = vec![None; m];
        for &v in &distinct {
            let mut cur = v;
            let mut ok = false;
            for _ in 0..64 {
                t.op(1);
                let p = hkey(cur, m);
                match a[p].replace(cur) {
                    None => {
                        ok = true;
                        break;
                    }
                    Some(out) => cur = out,
                }
                let q = h2(cur, m);
                match b[q].replace(cur) {
                    None => {
                        ok = true;
                        break;
                    }
                    Some(out) => cur = out,
                }
            }
            if !ok {
                rehashes += 1;
                m *= 2;
                continue 'again;
            }
            t.lazy(|| format!("insert {v}"), || Frame::Table { rows: (0..m).map(|k| (k.to_string(), format!("{} | {}", a[k].map(|x| x.to_string()).unwrap_or_default(), b[k].map(|x| x.to_string()).unwrap_or_default()))).collect(), hi: vec![] });
        }
        let found = distinct.iter().all(|&v| a[hkey(v, m)] == Some(v) || b[h2(v, m)] == Some(v));
        return Ok(obj! { "stored" => distinct.len(), "rehashes" => rehashes, "all_found" => found });
    }
}

fn ring_queue(i: &Input, t: &mut Tracer) -> Res {
    // Push each number; a negative number pops instead.
    let cap = (i.p("capacity", 8.0) as usize).max(1);
    let mut buf = vec![f64::NAN; cap];
    let (mut head, mut len) = (0usize, 0usize);
    let mut popped = Vec::new();
    let mut dropped = 0;
    for &v in &i.nums {
        t.op(1);
        if v < 0.0 || v as i64 % 3 == 0 {
            if len > 0 {
                popped.push(buf[head]);
                head = (head + 1) % cap;
                len -= 1;
            }
        } else if len < cap {
            buf[(head + len) % cap] = v;
            len += 1;
        } else {
            dropped += 1;
        }
        let shown: Vec<f64> = buf.clone();
        t.lazy(|| format!("head {head}, length {len}"), || Frame::Array { v: shown.iter().map(|x| if x.is_nan() { 0.0 } else { *x }).collect(), hi: vec![head], sel: (0..len).map(|k| (head + k) % cap).collect(), range: None });
    }
    Ok(obj! { "popped" => nums_json(&popped), "left" => len, "dropped" => dropped, "note" => "multiples of 3 pop, others push" })
}

fn linked_reverse(i: &Input, t: &mut Tracer) -> Res {
    let n = i.nums.len();
    let mut next: Vec<usize> = (0..n).map(|k| if k + 1 < n { k + 1 } else { NIL }).collect();
    let (mut prev, mut cur) = (NIL, if n > 0 { 0 } else { NIL });
    while cur != NIL {
        let nx = next[cur];
        next[cur] = prev;
        prev = cur;
        cur = nx;
        t.op(1);
        let nodes: Vec<(String, Option<usize>)> = (0..n).map(|k| (i.nums[k].to_string(), if next[k] == NIL { None } else { Some(next[k]) })).collect();
        t.lazy(|| "re-point one link".into(), || Frame::Tree { nodes, hi: vec![prev] });
    }
    let mut out = Vec::new();
    let mut c = prev;
    while c != NIL {
        out.push(i.nums[c]);
        c = next[c];
    }
    Ok(obj! { "reversed" => nums_json(&out) })
}

fn floyd_cycle(i: &Input, t: &mut Tracer) -> Res {
    // f(x) = (x² + c) mod m from x0: tail length μ and cycle length λ.
    let (m, c, x0) = (i.p("m", 255.0).max(1.0) as u64, i.p("c", 1.0) as u64, i.p("x0", 3.0) as u64);
    let f = |x: u64| (x * x + c) % m;
    let (mut a, mut b) = (f(x0), f(f(x0)));
    let mut path = vec![[0.0, x0 as f64]];
    while a != b {
        a = f(a);
        b = f(f(b));
        t.op(3);
        path.push([path.len() as f64, a as f64]);
        t.lazy(|| format!("tortoise {a}, hare {b}"), || Frame::Series { xy: path.clone(), marks: vec![[path.len() as f64 - 1.0, a as f64]] });
    }
    let mut mu = 0;
    a = x0;
    while a != b {
        a = f(a);
        b = f(b);
        mu += 1;
        t.op(2);
    }
    let mut lam = 1;
    b = f(a);
    while a != b {
        b = f(b);
        lam += 1;
        t.op(1);
    }
    Ok(obj! { "mu" => mu, "lambda" => lam })
}

pub fn entries() -> Vec<Entry> {
    let f = "data structures";
    let tr = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, f, problem, Kind::Tree, Shape::Nums, time, "n", fun);
    let arr = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, f, problem, Kind::Array, Shape::Nums, time, "n", fun);
    let tb = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, f, problem, Kind::Table, Shape::Nums, time, "n", fun);
    vec![
        tr("bst", "Binary search tree", "ordered set", "n log n", bst).worst("n^2").about("Smaller keys go left, larger go right. | Plain insertion, no balancing. | Height O(log n) on random input, O(n) on sorted input.").refs("Hibbard, JACM 9, 1962; Knuth, TAOCP vol. 3 §6.2.2").related("avl-tree,red-black-tree,treap,tree-sort"),
        tr("avl-tree", "AVL tree", "ordered set", "n log n", avl).about("A search tree that rotates to keep the two sides of every node within one level of each other. | Height-balanced insertion with single and double rotations. | Height ≤ 1.44 log₂ n.").refs("Adelson-Velsky & Landis, 1962").related("bst,red-black-tree").eq(r"h\le1.4405\log_2(n+2)-0.3277"),
        tr("red-black-tree", "Red–black tree (left-leaning)", "ordered set", "n log n", red_black).about("A search tree with red and black links that stays roughly balanced. | Sedgewick's left-leaning variant: rotate left, rotate right, flip colours. | Height ≤ 2 log₂(n + 1).").refs("Guibas & Sedgewick, FOCS 1978; Sedgewick, 2008").related("avl-tree,b-tree"),
        tr("treap", "Treap", "ordered set", "n log n", treap).about("A search tree by key and a heap by random priority at the same time. | Insert as a leaf, rotate up while the priority is larger. | Expected height O(log n).").refs("Seidel & Aragon, Algorithmica 16, 1996").related("bst,binary-heap"),
        tr("splay-tree", "Splay tree", "ordered set", "n log n", splay).about("Every accessed key is rotated to the root, so recently used keys are fast. | Zig, zig-zig and zig-zag steps. | O(log n) amortised per operation.").refs("Sleator & Tarjan, JACM 32(3), 1985").related("bst"),
        tr("b-tree", "B-tree", "ordered set", "n log n", btree).param("degree", 2.0, 2.0, 64.0, "minimum degree t").about("A wide, shallow search tree for disks: each node holds many keys. | CLRS insertion with pre-emptive splits (t = 2 is a 2-3-4 tree). | Height ≤ log_t((n+1)/2).").refs("Bayer & McCreight, Acta Informatica 1, 1972").related("red-black-tree"),
        e("skip-list", "Skip list", f, "ordered set", Kind::Grid, Shape::Nums, "n log n", "n", skip_list).about("A sorted linked list with express lanes chosen by coin flips. | Search from the top level down. | Expected O(log n) search.").refs("Pugh, CACM 33(6), 1990").related("bst"),
        tr("binary-heap", "Binary heap", "priority queue", "n log n", binary_heap).about("A tree where every parent is smaller than its children, stored in an array. | Sift-up on push, sift-down on pop. | O(log n) push and pop.").refs("Williams, CACM 7(6), 1964").related("heap-sort,d-ary-heap,leftist-heap").eq(r"\text{parent}(i)=\lfloor (i-1)/2\rfloor"),
        tr("d-ary-heap", "d-ary heap", "priority queue", "n log n", dary_heap).param("d", 4.0, 2.0, 16.0, "children per node").about("A heap with d children per node: shallower, faster pushes. | Parent (i−1)/d. | Push O(log_d n), pop O(d log_d n).").refs("Johnson, IPL 4, 1975").related("binary-heap"),
        tr("leftist-heap", "Leftist heap", "priority queue", "n log n", leftist).about("A heap that can be merged quickly: the right spine is always short. | Merge along right spines, swap children to keep rank. | O(log n) merge.").refs("Crane, 1972; Knuth, TAOCP vol. 3").related("skew-heap,pairing-heap"),
        tr("skew-heap", "Skew heap", "priority queue", "n log n", skew_heap).about("A self-adjusting leftist heap that always swaps children. | No rank stored. | O(log n) amortised merge.").refs("Sleator & Tarjan, SIAM J. Comput. 15, 1986").related("leftist-heap"),
        tr("pairing-heap", "Pairing heap", "priority queue", "n log n", pairing_heap).about("A simple heap with fast merges; deletion pairs up the children. | Two-pass pairing on pop. | O(log n) amortised pop, O(1) push.").refs("Fredman, Sedgewick, Sleator & Tarjan, Algorithmica 1, 1986").related("leftist-heap,binary-heap"),
        e("trie", "Trie (prefix tree)", f, "string set", Kind::Tree, Shape::Text, "n", "n σ", trie).about("Stores words letter by letter so shared beginnings are stored once. | Words from the word list (or the text), prefix from the pattern. | O(length) insert and lookup.").refs("de la Briandais, 1959; Fredkin, CACM 3(9), 1960").related("aho-corasick"),
        e("union-find", "Union–find (disjoint sets)", f, "disjoint sets", Kind::Tree, Shape::Nums, "n α(n)", "n", union_find).about("Keeps track of which items are in the same group, merging groups fast. | Pairs of numbers are unions; union by size, path halving. | Near-constant amortised time (inverse Ackermann).").refs("Galler & Fischer, CACM 7, 1964; Tarjan, JACM 22, 1975").related("kruskal,connected-components-dsu").eq(r"O(m\,\alpha(n))"),
        e("bloom-filter", "Bloom filter", f, "approximate membership", Kind::Bits, Shape::Nums, "n k", "m", bloom).param("bits", 256.0, 8.0, 1e6, "bits").param("hashes", 3.0, 1.0, 16.0, "hash functions").about("Answers 'maybe in the set' or 'definitely not' using a few bits per item. | k hash positions set per item. | No false negatives; false-positive rate ≈ (1 − e^{−kn/m})^k.").refs("Bloom, CACM 13(7), 1970").related("count-min-sketch,hyperloglog").eq(r"p\approx\left(1-e^{-kn/m}\right)^k"),
        e("count-min-sketch", "Count–min sketch", f, "frequency estimation", Kind::Grid, Shape::Nums, "n d", "w d", count_min).param("width", 32.0, 1.0, 1e5, "width").param("depth", 4.0, 1.0, 16.0, "depth").about("Counts how often things occur in a stream using a small table, never under-counting. | d rows of w counters, minimum over rows. | Error ≤ εN with probability 1 − δ for w = e/ε, d = ln 1/δ.").refs("Cormode & Muthukrishnan, J. Algorithms 55, 2005").related("bloom-filter"),
        e("hyperloglog", "HyperLogLog", f, "distinct count estimation", Kind::Bits, Shape::Nums, "n", "m", hyperloglog).param("bits", 6.0, 4.0, 16.0, "index bits (m = 2^bits registers)").about("Estimates how many different items a stream has from the longest runs of leading zeros in hashes. | Harmonic mean of 2^register, small-range correction. | Standard error 1.04/√m.").refs("Flajolet, Fusy, Gandouet & Meunier, AofA 2007").related("bloom-filter"),
        tr("segment-tree", "Segment tree", "range sum", "n + q log n", segment_tree).about("A tree of partial sums that answers 'sum from i to j' in log time. | Bottom-up iterative tree over a power-of-two array. | O(log n) query and update.").refs("Bentley, 1977; de Berg et al.").related("fenwick-tree,sparse-table"),
        arr("fenwick-tree", "Fenwick tree (binary indexed tree)", "range sum", "n log n", fenwick).about("Prefix sums with updates in log time, using the lowest set bit of indices. | i += i & −i to update, i −= i & −i to query. | O(log n).").refs("Fenwick, Software P&E 24(3), 1994; Ryabko, 1989").related("segment-tree"),
        arr("sparse-table", "Sparse table (RMQ)", "range minimum", "n log n", sparse_table).about("Answers 'smallest value between i and j' instantly after a log-size table. | Minimum of blocks of 2^k; two overlapping blocks per query. | O(n log n) build, O(1) query.").refs("Bender & Farach-Colton, LATIN 2000").related("segment-tree,lca-binary-lifting"),
        arr("sqrt-decomposition", "Square-root decomposition", "range sum", "n sqrt n", sqrt_decomp).about("Splits the array into √n blocks with stored sums. | Whole blocks plus edges per query. | O(√n) per query.").refs("folklore (Mo, 2009 for the query-order variant)").related("segment-tree"),
        arr("monotonic-queue", "Monotonic queue (sliding maximum)", "sliding window maximum", "n", monotonic_queue).param("window", 3.0, 1.0, 1e5, "window").about("The maximum of every window in one pass, keeping only candidates in a deque. | Drop smaller values from the back, expired from the front. | Θ(n) total.").refs("folklore; Lemire, 2006").related("sparse-table"),
        arr("lru-cache", "LRU cache", "cache simulation", "n", lru).param("capacity", 4.0, 1.0, 1e5, "capacity").about("Keeps the most recently used items and evicts the oldest. | Hash map + doubly linked list. | O(1) per access.").refs("Belady, 1966; Mattson et al., 1970").related("page-replacement-lru"),
        tb("hash-chaining", "Hash table (separate chaining)", "hash table", "n", chaining).param("buckets", 8.0, 1.0, 1e5, "buckets").about("Puts each key in a bucket by its hash; collisions share a list. | Multiplicative hash. | Expected O(1 + α) per operation.").refs("Luhn, IBM memo, 1953; Knuth, TAOCP vol. 3 §6.4").related("linear-probing,cuckoo-hashing"),
        tb("linear-probing", "Hash table (linear probing)", "hash table", "n", linear_probing).about("On a collision, tries the next slot, and the next… | Open addressing at load ≤ 1/2. | Expected probes ½(1 + 1/(1−α)) for hits.").refs("Peterson, 1957; Knuth, 1963").related("hash-chaining,cuckoo-hashing"),
        tb("cuckoo-hashing", "Cuckoo hashing", "hash table", "n", cuckoo).about("Two tables, two hash functions; a new key kicks the old one to its other place. | Rehash with a bigger table on a long chain of kicks. | Worst-case O(1) lookup.").refs("Pagh & Rodler, J. Algorithms 51, 2004").related("linear-probing"),
        arr("ring-buffer-queue", "Ring buffer queue", "queue", "n", ring_queue).param("capacity", 8.0, 1.0, 1e5, "capacity").about("A first-in first-out queue in a fixed array that wraps around. | Head index and length. | O(1) push and pop.").refs("Knuth, TAOCP vol. 1 §2.2.2").related("monotonic-queue"),
        e("linked-list-reversal", "Linked list reversal", f, "list reversal", Kind::Tree, Shape::Nums, "n", "1", linked_reverse).about("Turns a chain around by re-pointing each link. | Three pointers: previous, current, next. | Θ(n), O(1) extra space.").refs("folklore").related("floyd-cycle"),
        e("floyd-cycle", "Floyd's cycle detection", f, "cycle detection (sequence)", Kind::Series, Shape::Params, "n", "1", floyd_cycle).param("m", 255.0, 1.0, 1e9, "modulus").param("c", 1.0, 0.0, 1e9, "constant").param("x0", 3.0, 0.0, 1e9, "start").about("A slow and a fast walker on a sequence meet inside its loop. | Tortoise and hare on x → x² + c mod m, then tail μ and cycle λ. | O(μ + λ) steps, O(1) memory.").refs("Floyd (attributed); Knuth, TAOCP vol. 2 ex. 3.1-6").related("pollard-rho"),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{run, Input, Registry, Rng};
    use modeldive_core::Json;

    fn v(j: &Json, k: &str) -> Vec<f64> {
        j.get(k).and_then(Json::as_array).unwrap_or_else(|| panic!("{k}")).iter().map(|x| x.as_f64().unwrap()).collect()
    }

    #[test]
    fn ordered_sets_and_heaps() {
        let r = Registry::load(None);
        let mut g = Rng(12);
        for case in 0..30 {
            let n = case * 7 % 120;
            let nums: Vec<f64> = (0..n).map(|_| g.below(if case % 2 == 0 { 50 } else { 1000 }) as f64).collect();
            let mut want = nums.clone();
            want.sort_by(f64::total_cmp);
            want.dedup();
            let i = Input::nums(&nums);
            for id in ["bst", "avl-tree", "red-black-tree", "treap", "splay-tree", "b-tree", "skip-list"] {
                let o = run(r.get(id).unwrap(), &i, 100).out.unwrap();
                assert_eq!(v(&o, "inorder"), want, "{id}");
                if let Some(ok) = o.get("valid").and_then(Json::as_bool) {
                    assert!(ok, "{id} invariant");
                }
                if let Some(f) = o.get("found").and_then(Json::as_i64) {
                    assert_eq!(f as usize, nums.len(), "{id}: every key found, no half keys");
                }
                let h = o.get("height").and_then(Json::as_f64).unwrap_or(0.0);
                if id == "avl-tree" && !want.is_empty() {
                    assert!(h <= 1.4405 * (want.len() as f64 + 2.0).log2(), "AVL height {h}");
                }
                if id == "red-black-tree" && !want.is_empty() {
                    assert!(h <= 2.0 * (want.len() as f64 + 1.0).log2() + 1e-9);
                }
            }
            assert_eq!(run(r.get("splay-tree").unwrap(), &i, 0).out.unwrap().get("last_at_root").and_then(Json::as_bool), Some(true));
            let mut s = nums.clone();
            s.sort_by(f64::total_cmp);
            for id in ["binary-heap", "d-ary-heap", "leftist-heap", "skew-heap", "pairing-heap"] {
                assert_eq!(v(&run(r.get(id).unwrap(), &i, 0).out.unwrap(), "popped"), s, "{id}");
            }
        }
    }

    #[test]
    fn range_queries_and_sketches() {
        let r = Registry::load(None);
        let mut g = Rng(13);
        for n in [1usize, 2, 7, 31, 100] {
            let nums: Vec<f64> = (0..n).map(|_| g.below(100) as f64 - 30.0).collect();
            let i = Input::nums(&nums);
            let qs = super::queries(&i);
            let sums: Vec<f64> = qs.iter().map(|&(a, b)| nums[a..=b].iter().sum()).collect();
            let mins: Vec<f64> = qs.iter().map(|&(a, b)| nums[a..=b].iter().copied().fold(f64::INFINITY, f64::min)).collect();
            for id in ["segment-tree", "fenwick-tree", "sqrt-decomposition"] {
                assert_eq!(v(&run(r.get(id).unwrap(), &i, 0).out.unwrap(), "sums"), sums, "{id}");
            }
            assert_eq!(v(&run(r.get("sparse-table").unwrap(), &i, 0).out.unwrap(), "minimums"), mins);
            let w = 3usize;
            let maxs: Vec<f64> = if n >= w { nums.windows(w).map(|x| x.iter().copied().fold(f64::NEG_INFINITY, f64::max)).collect() } else { vec![] };
            assert_eq!(v(&run(r.get("monotonic-queue").unwrap(), &i, 0).out.unwrap(), "maximums"), maxs);
            for id in ["hash-chaining", "linear-probing", "cuckoo-hashing"] {
                assert_eq!(run(r.get(id).unwrap(), &i, 0).out.unwrap().get("all_found").and_then(Json::as_bool), Some(true), "{id}");
            }
            let mut rev = nums.clone();
            rev.reverse();
            assert_eq!(v(&run(r.get("linked-list-reversal").unwrap(), &i, 0).out.unwrap(), "reversed"), rev);
        }
        let big: Vec<f64> = (0..5000).map(|_| g.below(2000) as f64).collect();
        let i = Input::nums(&big);
        let b = run(r.get("bloom-filter").unwrap(), &i.clone().with("bits", 20000.0).with("hashes", 4.0), 0).out.unwrap();
        assert_eq!(b.get("false_negatives").and_then(Json::as_i64), Some(0));
        let (fp, ex) = (b.get("false_positive_rate").and_then(Json::as_f64).unwrap(), b.get("expected_rate").and_then(Json::as_f64).unwrap());
        assert!((fp - ex).abs() < 0.03, "{fp} vs {ex}");
        assert_eq!(run(r.get("count-min-sketch").unwrap(), &i, 0).out.unwrap().get("never_underestimates").and_then(Json::as_bool), Some(true));
        let h = run(r.get("hyperloglog").unwrap(), &i.clone().with("bits", 10.0), 0).out.unwrap();
        let (est, truth) = (h.get("estimate").and_then(Json::as_f64).unwrap(), h.get("distinct").and_then(Json::as_f64).unwrap());
        assert!((est - truth).abs() / truth < 0.1, "HLL {est} vs {truth}");
        // LRU against a brute-force list.
        let seq: Vec<f64> = (0..300).map(|_| g.below(10) as f64).collect();
        let mut list: Vec<f64> = Vec::new();
        let mut hits = 0;
        for &x in &seq {
            if let Some(p) = list.iter().position(|&y| y == x) {
                hits += 1;
                list.remove(p);
            } else if list.len() == 4 {
                list.pop();
            }
            list.insert(0, x);
        }
        assert_eq!(run(r.get("lru-cache").unwrap(), &Input::nums(&seq), 0).out.unwrap().get("hits").and_then(Json::as_i64), Some(hits));
        let uf = run(r.get("union-find").unwrap(), &Input::nums(&[0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 5.0, 5.0]), 0).out.unwrap();
        assert_eq!(uf.get("sets").and_then(Json::as_i64), Some(3));
        let mut ti = Input::text("", "ca");
        ti.words = vec!["car".into(), "cat".into(), "dog".into(), "cart".into()];
        let o = run(r.get("trie").unwrap(), &ti, 0).out.unwrap();
        assert_eq!((o.get("words_with_prefix").and_then(Json::as_i64), o.get("all_found").and_then(Json::as_bool), o.get("nodes").and_then(Json::as_i64)), (Some(3), Some(true), Some(9)));
        let fc = run(r.get("floyd-cycle").unwrap(), &Input::default().with("m", 255.0).with("c", 1.0).with("x0", 3.0), 0).out.unwrap();
        // Brute force μ and λ.
        let mut seen = std::collections::HashMap::new();
        let mut x = 3u64;
        let mut k = 0;
        while !seen.contains_key(&x) {
            seen.insert(x, k);
            x = (x * x + 1) % 255;
            k += 1;
        }
        assert_eq!(fc.get("mu").and_then(Json::as_i64), Some(seen[&x]));
        assert_eq!(fc.get("lambda").and_then(Json::as_i64), Some(k - seen[&x]));
        let q = run(r.get("ring-buffer-queue").unwrap(), &Input::nums(&[1.0, 2.0, 3.0, 4.0, 6.0, 5.0]), 0).out.unwrap();
        assert_eq!(v(&q, "popped"), vec![1.0, 2.0]);
    }
}
