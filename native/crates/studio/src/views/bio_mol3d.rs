//! Bioinformatics round three: the protein structure as a 3-D scene for `f3d::Stage` (Metal on
//! macOS, CPU canvas elsewhere; the same scene is the headset's `View::scene`). Representations
//! can be combined: cartoon ribbon (Catmull–Rom spline through C-alpha, wide on helices, flat
//! blocks on strands, thin on coil; secondary structure from HELIX/SHEET records or, when the
//! file has none, from C-alpha geometry), sticks (all heavy atoms, bonds by covalent distance),
//! a van-der-Waals sphere "surface" (translucent), residue contacts, per-residue attention halos
//! from the protein model and a mutation-sensitivity column per residue (mean |Δ log p| of the
//! scan). Residue nodes carry labels (`K12`) for the stage's label system and find/focus.

use modeldive_core::bio::{self, Structure};

use crate::xr::scene::{Edge, Node, Pick, Scene};

/// Scene metres per ångström (a 30 Å domain is about 1.2 m: big enough to walk into).
pub const SCALE: f64 = 0.04;
/// Where the structure's centre sits in the room.
pub const CENTRE: [f32; 3] = [0.0, 1.4, -0.6];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MolStyle {
    pub ribbon: bool,
    pub sticks: bool,
    pub surface: bool,
    pub contacts: bool,
    pub attention: bool,
    pub mutations: bool,
}

impl Default for MolStyle {
    fn default() -> Self {
        MolStyle { ribbon: true, sticks: false, surface: false, contacts: true, attention: true, mutations: true }
    }
}

pub const STYLE_KEYS: [&str; 6] = ["ribbon", "sticks", "surface", "contacts", "attention", "mutations"];

impl MolStyle {
    pub fn get(&self, k: usize) -> bool {
        [self.ribbon, self.sticks, self.surface, self.contacts, self.attention, self.mutations][k]
    }
    pub fn set(&mut self, k: usize, v: bool) {
        match k {
            0 => self.ribbon = v,
            1 => self.sticks = v,
            2 => self.surface = v,
            3 => self.contacts = v,
            4 => self.attention = v,
            _ => self.mutations = v,
        }
    }
    /// "ribbon,sticks" → only those on; unknown words are an error.
    pub fn parse(s: &str) -> Result<MolStyle, String> {
        let mut m = MolStyle { ribbon: false, sticks: false, surface: false, contacts: false, attention: false, mutations: false };
        for w in s.split([',', ' ', '+']).map(str::trim).filter(|w| !w.is_empty()) {
            let k = STYLE_KEYS.iter().position(|x| *x == w).ok_or_else(|| format!("unknown style {w:?}: {}", STYLE_KEYS.join(", ")))?;
            m.set(k, true);
        }
        Ok(m)
    }
    pub fn key(&self) -> String {
        STYLE_KEYS.iter().enumerate().filter(|(k, _)| self.get(*k)).map(|(_, s)| *s).collect::<Vec<_>>().join(",")
    }
}

/// Secondary structure per C-alpha: 'H', 'E' or 'C'. File records win; otherwise geometry
/// (i→i+3 ≈ 4.6–6 Å twice in a row = helix, i→i+2 > 6.2 Å three times = strand).
pub fn secondary(s: &Structure) -> Vec<char> {
    let ca = s.ca();
    let mut out = vec!['C'; ca.len()];
    if !s.ss.is_empty() {
        for (i, a) in ca.iter().enumerate() {
            if let Some(r) = s.ss.iter().find(|r| r.0 == a.0 && a.1 >= r.1 && a.1 <= r.2) {
                out[i] = r.3;
            }
        }
        return out;
    }
    let d = |i: usize, j: usize| bio::dist(ca[i].3, ca[j].3);
    for i in 0..ca.len() {
        if i + 4 < ca.len() && (0..2).all(|k| (4.6..6.0).contains(&d(i + k, i + k + 3))) {
            for o in out.iter_mut().skip(i).take(5) {
                *o = 'H';
            }
        }
    }
    for i in 0..ca.len().saturating_sub(4) {
        if (0..3).all(|k| d(i + k, i + k + 2) > 6.2) && out[i..i + 5].iter().all(|c| *c != 'H') {
            for o in out.iter_mut().skip(i).take(5) {
                *o = 'E';
            }
        }
    }
    out
}

fn cpk(e: &str) -> ([u8; 3], f64) {
    match e.to_ascii_uppercase().as_str() {
        "C" => ([144, 144, 144], 1.7),
        "N" => ([48, 80, 248], 1.55),
        "O" => ([255, 13, 13], 1.52),
        "S" => ([230, 200, 50], 1.8),
        "P" => ([255, 128, 0], 1.8),
        "H" => ([235, 235, 235], 1.2),
        _ => ([200, 100, 200], 1.8),
    }
}

fn catmull(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3], t: f64) -> [f64; 3] {
    let (t2, t3) = (t * t, t * t * t);
    [0, 1, 2].map(|k| 0.5 * (2.0 * p1[k] + (p2[k] - p0[k]) * t + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2 + (3.0 * p1[k] - p0[k] - 3.0 * p2[k] + p3[k]) * t3))
}

/// Everything the structure scene can overlay.
pub struct Overlays<'a> {
    /// Contact pairs (i, j, strength 0–1) over C-alpha indices.
    pub contacts: &'a [(usize, usize, f32)],
    /// Attention received per residue (0–1), same length as the C-alpha trace or empty.
    pub attention: &'a [f32],
    /// Mutation scan: residue × amino acid Δ log p, or empty.
    pub scan: &'a [Vec<f32>],
    pub pick: Option<usize>,
}

/// The structure scene (nodes `ca{i}` are the residues; other ids: `rib*`, `at*`, `vdw*`,
/// `att*`, `mut*`, edges `bb*`, `rb*`, `bd*`, `ct*`).
pub fn structure_scene(s: &Structure, st: MolStyle, ov: &Overlays, source: &str) -> Scene {
    let ca = s.ca();
    let n = ca.len().max(1) as f64;
    let c = [0, 1, 2].map(|k| ca.iter().map(|a| a.3[k]).sum::<f64>() / n);
    let place = |x: [f64; 3]| [CENTRE[0] + ((x[0] - c[0]) * SCALE) as f32, CENTRE[1] + ((x[1] - c[1]) * SCALE) as f32, CENTRE[2] + ((x[2] - c[2]) * SCALE) as f32];
    let ss = secondary(s);
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let res_pick = |i: usize| Pick { token: Some(i), ..Default::default() };
    // Residues: always present (small when another representation draws the chain), labelled.
    for (i, a) in ca.iter().enumerate() {
        let f = i as f32 / n as f32;
        let on = ov.pick == Some(i);
        let rad = if on { 0.03 } else if st.ribbon || st.sticks { 0.009 } else { 0.022 };
        let col = if on { [250, 210, 40] } else { [(60.0 + 180.0 * f) as u8, 110, (230.0 - 150.0 * f) as u8] };
        let ssn = match ss[i] {
            'H' => "helix",
            'E' => "strand",
            _ => "coil",
        };
        nodes.push(Node::sphere(format!("ca{i}"), "residue", place(a.3), rad, col).label(format!("{}{}", bio::three_to_one(a.2), a.1)).pick(res_pick(i)).info(format!("chain {} residue {} {} · {ssn}", a.0, a.1, a.2)));
        if i > 0 && !st.ribbon && ca[i - 1].0 == a.0 {
            edges.push(Edge::new(format!("bb{i}"), format!("ca{}", i - 1), format!("ca{i}"), 0.8, [120, 130, 150]));
        }
    }
    // Cartoon ribbon: spline samples between consecutive C-alphas of one chain.
    if st.ribbon && ca.len() > 1 {
        const SUB: usize = 5;
        let mut prev: Option<String> = None;
        let mut k = 0;
        for i in 0..ca.len() - 1 {
            if ca[i].0 != ca[i + 1].0 {
                prev = None;
                continue;
            }
            let g = |j: isize| ca[(j.clamp(0, ca.len() as isize - 1)) as usize].3;
            let (p0, p1, p2, p3) = (g(i as isize - 1), g(i as isize), g(i as isize + 1), g(i as isize + 2));
            for t in 0..SUB {
                let q = catmull(p0, p1, p2, p3, t as f64 / SUB as f64);
                let kind = if t * 2 < SUB { ss[i] } else { ss[i + 1] };
                let (col, w): ([u8; 3], f32) = match kind {
                    'H' => ([214, 70, 160], 3.2),
                    'E' => ([240, 170, 40], 2.6),
                    _ => ([150, 160, 175], 1.0),
                };
                let ssn = match kind {
                    'H' => "helix",
                    'E' => "strand",
                    _ => "coil",
                };
                let id = format!("rib{k}");
                let node = if kind == 'E' { Node::cube(id.clone(), "ribbon", place(q), [0.016, 0.005, 0.016], col) } else { Node::sphere(id.clone(), "ribbon", place(q), if kind == 'H' { 0.016 } else { 0.007 }, col) };
                nodes.push(node.pick(res_pick(i)).info(format!("chain {} residue {} {} · {ssn}", ca[i].0, ca[i].1, ca[i].2)));
                if let Some(p) = &prev {
                    edges.push(Edge::new(format!("rb{k}"), p.clone(), id.clone(), w, col));
                }
                prev = Some(id);
                k += 1;
            }
        }
        if let (Some(p), Some(l)) = (prev, ca.last()) {
            nodes.push(Node::sphere(format!("rib{k}"), "ribbon", place(l.3), 0.007, [150, 160, 175]));
            edges.push(Edge::new(format!("rb{k}"), p, format!("rib{k}"), 1.0, [150, 160, 175]));
        }
    }
    // Atoms for sticks and the sphere surface (heavy atoms, capped for very large files).
    let atoms: Vec<&bio::Atom> = s.atoms.iter().filter(|a| !a.element.eq_ignore_ascii_case("H")).take(6000).collect();
    if st.sticks {
        for (k, a) in atoms.iter().enumerate() {
            nodes.push(Node::sphere(format!("at{k}"), "atom", place(a.xyz), 0.008, cpk(&a.element).0).info(format!("{} {} {}{}", a.name, a.element, a.res_name, a.res_seq)));
        }
        // Bonds: a 2 Å grid hash, covalent if closer than 1.9 Å (2.1 with sulphur).
        let mut grid: std::collections::HashMap<[i32; 3], Vec<usize>> = std::collections::HashMap::new();
        let cell = |x: [f64; 3]| [0, 1, 2].map(|k| (x[k] / 2.0).floor() as i32);
        for (k, a) in atoms.iter().enumerate() {
            grid.entry(cell(a.xyz)).or_default().push(k);
        }
        let mut b = 0;
        for (k, a) in atoms.iter().enumerate() {
            let g = cell(a.xyz);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        for &j in grid.get(&[g[0] + dx, g[1] + dy, g[2] + dz]).map(|v| v.as_slice()).unwrap_or(&[]) {
                            if j <= k {
                                continue;
                            }
                            let lim = if a.element.eq_ignore_ascii_case("S") || atoms[j].element.eq_ignore_ascii_case("S") { 2.1 } else { 1.9 };
                            if bio::dist(a.xyz, atoms[j].xyz) < lim {
                                edges.push(Edge::new(format!("bd{b}"), format!("at{k}"), format!("at{j}"), 1.4, cpk(&a.element).0));
                                b += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    if st.surface {
        // Without side-chain atoms (a C-alpha-only file) the residues get 3.8 Å spheres.
        let only_ca = atoms.iter().all(|a| a.name == "CA");
        for (k, a) in atoms.iter().enumerate() {
            let (col, r) = cpk(&a.element);
            let r = if only_ca { 3.8 } else { r };
            nodes.push(Node::sphere(format!("vdw{k}"), "surface", place(a.xyz), (r * SCALE) as f32, col).alpha(0.35));
        }
    }
    if st.contacts {
        for (k, &(i, j, w)) in ov.contacts.iter().enumerate() {
            if i < ca.len() && j < ca.len() {
                edges.push(Edge::new(format!("ct{k}"), format!("ca{i}"), format!("ca{j}"), 0.2 + 0.4 * w, [230, 160, 40]));
            }
        }
    }
    if st.attention && ov.attention.len() == ca.len() {
        for (i, a) in ca.iter().enumerate() {
            let v = ov.attention[i].clamp(0.0, 1.0);
            nodes.push(Node::sphere(format!("att{i}"), "attention", place(a.3), 0.02 + 0.05 * v, [(90.0 + 160.0 * v) as u8, (120.0 - 40.0 * v) as u8, (220.0 - 180.0 * v) as u8]).alpha(0.25 + 0.5 * v).pick(res_pick(i)).info(format!("attention received {v:.2}")));
        }
    }
    if st.mutations && ov.scan.len() == ca.len() {
        let sens: Vec<f32> = ov.scan.iter().map(|r| r.iter().map(|v| v.abs()).sum::<f32>() / r.len().max(1) as f32).collect();
        let mx = sens.iter().fold(1e-6f32, |m, v| m.max(*v));
        for (i, a) in ca.iter().enumerate() {
            let h = sens[i] / mx;
            let mut p = place(a.3);
            p[1] += 0.03 + 0.06 * h;
            nodes.push(Node::cube(format!("mut{i}"), "mutation", p, [0.006, 0.03 + 0.06 * h, 0.006], [230, (200.0 - 150.0 * h) as u8, 70]).pick(res_pick(i)).info(format!("mutation sensitivity {:.2} (mean |Δ log p|)", sens[i])));
        }
    }
    let top_y = ca.iter().map(|a| place(a.3)[1]).fold(CENTRE[1], f32::max);
    nodes.push(Node::sphere("title", "label", [CENTRE[0], top_y + 0.14, CENTRE[2]], 0.004, [130, 140, 155]).label(format!("{} · {} residues", s.title, ca.len())).info(st.key()));
    Scene { source: source.into(), style: "world".into(), title: s.title.clone(), family: "dataset".into(), nodes, edges, timeline: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn helix(n: usize) -> Structure {
        // Ideal α-helix C-alpha: radius 2.3 Å, 100° per residue, 1.5 Å rise; with N, C, O atoms.
        let mut s = Structure { title: "helix".into(), ..Default::default() };
        for i in 0..n {
            let a = (i as f64) * 100f64.to_radians();
            let p = [2.3 * a.cos(), 2.3 * a.sin(), 1.5 * i as f64];
            for (name, el, off) in [("N", "N", [-0.9, 0.6, -0.5]), ("CA", "C", [0.0; 3]), ("C", "C", [1.0, 0.8, 0.4]), ("O", "O", [1.6, 1.8, 0.4])] {
                s.atoms.push(bio::Atom { serial: s.atoms.len() as u32 + 1, name: name.into(), res_name: "ALA".into(), chain: "A".into(), res_seq: i as i32 + 1, xyz: [p[0] + off[0], p[1] + off[1], p[2] + off[2]], b: 0.0, element: el.into(), hetero: false });
            }
        }
        s
    }

    #[test]
    fn helix_detected_and_layers_built() {
        let s = helix(12);
        assert!(secondary(&s).iter().filter(|c| **c == 'H').count() >= 10, "{:?}", secondary(&s));
        let scan = vec![vec![-1.0; 20]; 12];
        let ov = Overlays { contacts: &[(0, 4, 0.5)], attention: &[0.5; 12], scan: &scan, pick: Some(3) };
        let all = MolStyle { ribbon: true, sticks: true, surface: true, contacts: true, attention: true, mutations: true };
        let sc = structure_scene(&s, all, &ov, "t");
        let kinds = |k: &str| sc.nodes.iter().filter(|n| n.kind == k).count();
        assert_eq!(kinds("residue"), 12);
        assert_eq!(kinds("ribbon"), 11 * 5 + 1);
        assert_eq!(kinds("atom"), 48);
        assert_eq!(kinds("surface"), 48);
        assert_eq!(kinds("attention"), 12);
        assert_eq!(kinds("mutation"), 12);
        assert!(sc.edges.iter().filter(|e| e.id.starts_with("bd")).count() >= 24);
        assert!(sc.edges.iter().any(|e| e.id == "ct0"));
        assert_eq!(sc.style, "world");
        assert!(sc.nodes.iter().any(|n| n.id == "title" && n.kind == "label"));
        assert_eq!(MolStyle::parse("ribbon,sticks").unwrap().key(), "ribbon,sticks");
        assert!(MolStyle::parse("cartoonish").is_err());
        // Strand detection both from PDB SHEET records and from extended C-alpha geometry.
        let mut sheet = Structure { title: "strand".into(), ..Default::default() };
        for i in 0..8 {
            sheet.atoms.push(bio::Atom { serial: i as u32 + 1, name: "CA".into(), res_name: "VAL".into(), chain: "A".into(), res_seq: i + 1, xyz: [0.0, 3.3 * i as f64, if i % 2 == 0 { 0.0 } else { 0.8 }], b: 0.0, element: "C".into(), hetero: false });
        }
        assert!(secondary(&sheet).iter().filter(|c| **c == 'E').count() >= 6);
        sheet.ss.push(("A".into(), 2, 7, 'E'));
        assert_eq!(secondary(&sheet), vec!['C', 'E', 'E', 'E', 'E', 'E', 'E', 'C']);
    }
}
