//! A force-directed graph layout of our own: springs along edges, Barnes–Hut repulsion between
//! all nodes, a weak pull to the centre, and a cooling step size. Deterministic for a seed (the
//! start positions come from our xorshift, every sum runs in a fixed order, no threads), and
//! incremental: `step` advances one iteration, so a worker thread can run it while the window
//! draws the latest positions. A pinned node (being dragged) keeps the position it is given.

#[derive(Debug, Clone)]
pub struct Layout {
    pub pos: Vec<[f32; 2]>,
    vel: Vec<[f32; 2]>,
    /// Undirected edges, each once.
    pub edges: Vec<(u32, u32)>,
    pub pinned: Option<usize>,
    pub iteration: usize,
    /// Current step limit (shrinks as the layout cools).
    pub temperature: f32,
    /// Ideal edge length.
    k: f32,
    /// Separate components laid out side by side keep this group per node (MUTAG batches).
    group: Vec<u32>,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A Barnes–Hut quadtree node: centre of mass, count, square bounds, children.
struct Quad {
    cx: f32,
    cy: f32,
    mass: f32,
    x0: f32,
    y0: f32,
    size: f32,
    kids: [u32; 4],
    leaf: Option<u32>,
}

const NONE: u32 = u32::MAX;

struct Tree {
    q: Vec<Quad>,
}

impl Tree {
    fn build(pos: &[[f32; 2]]) -> Tree {
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for p in pos {
            x0 = x0.min(p[0]);
            y0 = y0.min(p[1]);
            x1 = x1.max(p[0]);
            y1 = y1.max(p[1]);
        }
        let size = (x1 - x0).max(y1 - y0).max(1e-3) * 1.0001;
        let mut t = Tree { q: Vec::with_capacity(pos.len() * 2) };
        t.q.push(Quad { cx: 0.0, cy: 0.0, mass: 0.0, x0, y0, size, kids: [NONE; 4], leaf: None });
        for (i, p) in pos.iter().enumerate() {
            t.insert(0, i as u32, *p, pos, 0);
        }
        t
    }
    fn child(&mut self, at: usize, p: [f32; 2]) -> usize {
        let h = self.q[at].size / 2.0;
        let (qx, qy) = ((p[0] >= self.q[at].x0 + h) as usize, (p[1] >= self.q[at].y0 + h) as usize);
        let k = qy * 2 + qx;
        if self.q[at].kids[k] == NONE {
            let (x0, y0) = (self.q[at].x0 + qx as f32 * h, self.q[at].y0 + qy as f32 * h);
            self.q.push(Quad { cx: 0.0, cy: 0.0, mass: 0.0, x0, y0, size: h, kids: [NONE; 4], leaf: None });
            let id = (self.q.len() - 1) as u32;
            self.q[at].kids[k] = id;
        }
        self.q[at].kids[k] as usize
    }
    fn insert(&mut self, at: usize, i: u32, p: [f32; 2], pos: &[[f32; 2]], depth: usize) {
        let m = self.q[at].mass;
        self.q[at].cx = (self.q[at].cx * m + p[0]) / (m + 1.0);
        self.q[at].cy = (self.q[at].cy * m + p[1]) / (m + 1.0);
        self.q[at].mass = m + 1.0;
        if m == 0.0 {
            self.q[at].leaf = Some(i);
            return;
        }
        if depth > 40 {
            return;
        }
        if let Some(old) = self.q[at].leaf.take() {
            let c = self.child(at, pos[old as usize]);
            self.insert(c, old, pos[old as usize], pos, depth + 1);
        }
        let c = self.child(at, p);
        self.insert(c, i, p, pos, depth + 1);
    }
    /// Repulsive force on point `p` (excluding node `me`): strength `k² / d`.
    fn force(&self, at: usize, me: u32, p: [f32; 2], k2: f32, theta: f32, out: &mut [f32; 2]) {
        let q = &self.q[at];
        if q.mass == 0.0 || q.leaf == Some(me) && q.mass == 1.0 {
            return;
        }
        let (dx, dy) = (p[0] - q.cx, p[1] - q.cy);
        let d2 = dx * dx + dy * dy;
        let leafish = q.kids.iter().all(|&k| k == NONE);
        if leafish || q.size * q.size < theta * theta * d2 {
            let d2 = d2.max(1e-4);
            let s = k2 * q.mass / d2;
            out[0] += dx * s;
            out[1] += dy * s;
            return;
        }
        for &kid in &q.kids {
            if kid != NONE {
                self.force(kid as usize, me, p, k2, theta, out);
            }
        }
    }
}

impl Layout {
    /// Start positions on a seeded spiral jitter; `group` places separate graphs of a batch apart.
    pub fn new(n: usize, src: &[u32], dst: &[u32], group: &[u32], seed: u64) -> Layout {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut edges: Vec<(u32, u32)> = src.iter().zip(dst).filter(|(a, b)| a != b).map(|(&a, &b)| (a.min(b), a.max(b))).collect();
        edges.sort_unstable();
        edges.dedup();
        let groups = group.iter().max().map_or(1, |&g| g as usize + 1);
        let side = (groups as f32).sqrt().ceil().max(1.0);
        let per = (n as f32 / groups as f32).max(1.0);
        let k = 1.0;
        let spread = per.sqrt() * k;
        let pos = (0..n)
            .map(|i| {
                let g = group.get(i).copied().unwrap_or(0) as f32;
                let (gx, gy) = ((g % side) * spread * 3.0, (g / side).floor() * spread * 3.0);
                [gx + (rng.next() - 0.5) * spread * 2.0, gy + (rng.next() - 0.5) * spread * 2.0]
            })
            .collect();
        Layout { pos, vel: vec![[0.0; 2]; n], edges, pinned: None, iteration: 0, temperature: spread * 0.1, k, group: group.to_vec() }
    }

    pub fn len(&self) -> usize {
        self.pos.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// One iteration. Returns the largest move (the layout has settled when this is tiny).
    pub fn step(&mut self) -> f32 {
        let n = self.pos.len();
        if n == 0 {
            return 0.0;
        }
        let k2 = self.k * self.k;
        let tree = Tree::build(&self.pos);
        let mut force = vec![[0f32; 2]; n];
        for (i, f) in force.iter_mut().enumerate() {
            tree.force(0, i as u32, self.pos[i], k2, 0.9, f);
        }
        for &(a, b) in &self.edges {
            let (a, b) = (a as usize, b as usize);
            let (dx, dy) = (self.pos[b][0] - self.pos[a][0], self.pos[b][1] - self.pos[a][1]);
            let d = (dx * dx + dy * dy).sqrt().max(1e-4);
            let s = d / self.k;
            force[a][0] += dx * s;
            force[a][1] += dy * s;
            force[b][0] -= dx * s;
            force[b][1] -= dy * s;
        }
        // Gravity towards each group's centre keeps components from drifting off.
        let groups = self.group.iter().max().map_or(1, |&g| g as usize + 1);
        let mut centre = vec![[0f32; 3]; groups];
        for i in 0..n {
            let g = self.group.get(i).copied().unwrap_or(0) as usize;
            centre[g][0] += self.pos[i][0];
            centre[g][1] += self.pos[i][1];
            centre[g][2] += 1.0;
        }
        // Stronger for big graphs, so small components stay near the main one.
        for i in 0..n {
            let g = self.group.get(i).copied().unwrap_or(0) as usize;
            let c = centre[g];
            let pull = 0.05 * (c[2].sqrt() / 10.0).max(1.0);
            let (dx, dy) = (c[0] / c[2] - self.pos[i][0], c[1] / c[2] - self.pos[i][1]);
            force[i][0] += dx * pull;
            force[i][1] += dy * pull;
        }
        let mut largest = 0f32;
        let t = self.temperature;
        for i in 0..n {
            if self.pinned == Some(i) {
                self.vel[i] = [0.0; 2];
                continue;
            }
            let v = &mut self.vel[i];
            v[0] = (v[0] + force[i][0] * 0.02) * 0.6;
            v[1] = (v[1] + force[i][1] * 0.02) * 0.6;
            let m = (v[0] * v[0] + v[1] * v[1]).sqrt();
            if m > t {
                v[0] *= t / m;
                v[1] *= t / m;
            }
            self.pos[i][0] += v[0];
            self.pos[i][1] += v[1];
            largest = largest.max(m.min(t));
        }
        self.temperature = (self.temperature * 0.985).max(0.005);
        self.iteration += 1;
        largest
    }

    /// Run until settled or `max` iterations.
    pub fn settle(&mut self, max: usize) {
        for _ in 0..max {
            if self.step() < 1e-3 {
                break;
            }
        }
    }

    /// Move a node (dragging) and pin it there; `None` releases. Warms the layout a little.
    pub fn pin(&mut self, node: Option<usize>, at: Option<[f32; 2]>) {
        self.pinned = node;
        if let (Some(i), Some(p)) = (node, at) {
            if i < self.pos.len() {
                self.pos[i] = p;
                self.temperature = self.temperature.max(0.3);
            }
        }
    }

    /// Bounds (min x, min y, max x, max y).
    pub fn bounds(&self) -> [f32; 4] {
        let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for p in &self.pos {
            b[0] = b[0].min(p[0]);
            b[1] = b[1].min(p[1]);
            b[2] = b[2].max(p[0]);
            b[3] = b[3].max(p[1]);
        }
        if self.pos.is_empty() {
            return [0.0, 0.0, 1.0, 1.0];
        }
        b
    }
}
