//! Genome assembly with a de Bruijn graph: error-free reads (simulated) are cut into words of k
//! letters, each word becomes a link between its first and its last k-1 letters, and a walk that
//! uses every link once spells the sequence back. Repeats longer than k-1 letters tangle it.

use super::sequencing::{rows, segment, xpos};
use super::{mark, step, Chart, Group, Param, Params, Process, Rng, Shape};
use crate::bio5::Run;
use modeldive_core::{obj, Json};
use std::collections::{BTreeMap, BTreeSet};

pub struct Assembly;

const PARAMS: &[Param] = &[
    Param::whole("k", mark("Word length k"), "Assembly: the length of the words the reads are cut into.", 7.0, 3.0, 12.0),
    Param::whole("reads", mark("Reads"), "Sequencing, assembly and variant calling: how many simulated reads to take.", 16.0, 6.0, 40.0),
];

const DIM: [u8; 3] = [90, 96, 110];
const PALETTE: [[u8; 3]; 6] = [[90, 200, 120], [100, 160, 250], [250, 200, 90], [240, 110, 110], [190, 130, 240], [90, 210, 210]];
/// How much of a big graph is drawn.
const NODES_DRAWN: usize = 150;
const LINKS_DRAWN: usize = 250;

/// How long the simulated reads are for this DNA and k.
pub fn read_length(n: usize, k: usize) -> usize {
    n.min((2 * k).max(20).max(n / 4))
}

/// Simulated error-free reads: the first lies at the start, the second at the end (so the ends
/// are not lost), the others start at seeded random places.
pub fn simulate(dna: &str, reads: usize, len: usize) -> Vec<(usize, String)> {
    let n = dna.len();
    if n == 0 || len == 0 || len > n {
        return Vec::new();
    }
    let mut rng = Rng::new(0xA55E_0002);
    (0..reads)
        .map(|r| {
            let start = match r {
                0 => 0,
                1 => n - len,
                _ => rng.below(n - len + 1),
            };
            (start, dna[start..start + len].to_string())
        })
        .collect()
}

/// A de Bruijn graph and what was read out of it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Built {
    /// The distinct words of k letters, sorted; word `e` is link `e`.
    pub kmers: Vec<String>,
    /// The distinct (k-1)-letter nodes, sorted.
    pub nodes: Vec<String>,
    /// Link `e` goes from node `.0` to node `.1`.
    pub edges: Vec<(usize, usize)>,
    /// The links of each contig, in the order walked.
    pub paths: Vec<Vec<usize>>,
    pub contigs: Vec<String>,
    /// Whether every connected part had a walk that uses each link once.
    pub eulerian: bool,
    /// Nodes with more than one way in or out: where a repeat makes the walk choose.
    pub branching: usize,
}

fn root(parent: &mut [usize], mut v: usize) -> usize {
    while parent[v] != v {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    v
}

/// Build the graph of the reads' k-mers and read the contigs out of it.
pub fn assemble(reads: &[String], k: usize) -> Built {
    let mut b = Built { eulerian: true, ..Default::default() };
    if k < 2 {
        return b;
    }
    let words: BTreeSet<&str> = reads.iter().filter(|r| r.len() >= k).flat_map(|r| (0..=r.len() - k).map(move |i| &r[i..i + k])).collect();
    let names: BTreeSet<&str> = words.iter().flat_map(|w| [&w[..k - 1], &w[1..]]).collect();
    let index: BTreeMap<&str, usize> = names.iter().enumerate().map(|(i, s)| (*s, i)).collect();
    b.kmers = words.iter().map(|w| w.to_string()).collect();
    b.nodes = names.iter().map(|s| s.to_string()).collect();
    b.edges = words.iter().map(|w| (index.get(&w[..k - 1]).copied().unwrap_or(0), index.get(&w[1..]).copied().unwrap_or(0))).collect();
    let nn = b.nodes.len();
    let (mut ins, mut adj) = (vec![0usize; nn], vec![Vec::new(); nn]);
    let mut parent: Vec<usize> = (0..nn).collect();
    for (e, &(u, v)) in b.edges.iter().enumerate() {
        adj[u].push(e);
        ins[v] += 1;
        let (ru, rv) = (root(&mut parent, u), root(&mut parent, v));
        parent[ru.max(rv)] = ru.min(rv);
    }
    b.branching = (0..nn).filter(|&v| ins[v] > 1 || adj[v].len() > 1).count();
    let mut parts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for v in 0..nn {
        let r = root(&mut parent, v);
        parts.entry(r).or_default().push(v);
    }
    let mut ptr = vec![0usize; nn];
    for members in parts.values() {
        let starts: Vec<usize> = members.iter().copied().filter(|&v| adj[v].len() == ins[v] + 1).collect();
        let ends = members.iter().filter(|&&v| ins[v] == adj[v].len() + 1).count();
        let uneven = members.iter().filter(|&&v| adj[v].len().abs_diff(ins[v]) > 1).count();
        let walkable = uneven == 0 && ((starts.len() == 1 && ends == 1) || (starts.is_empty() && ends == 0));
        if walkable {
            // Hierholzer: follow unused links until stuck, backing up to splice in side loops.
            let Some(start) = starts.first().copied().or_else(|| members.iter().copied().find(|&v| !adj[v].is_empty())) else { continue };
            let mut stack = vec![(start, usize::MAX)];
            let mut path = Vec::new();
            while let Some(&(v, came)) = stack.last() {
                if ptr[v] < adj[v].len() {
                    let e = adj[v][ptr[v]];
                    ptr[v] += 1;
                    stack.push((b.edges[e].1, e));
                } else {
                    stack.pop();
                    if came != usize::MAX {
                        path.push(came);
                    }
                }
            }
            path.reverse();
            b.paths.push(path);
        } else {
            // No such walk: keep only what is certain, the stretches between the forks.
            b.eulerian = false;
            for &v in members.iter().filter(|&&v| !(ins[v] == 1 && adj[v].len() == 1)) {
                for &e in &adj[v] {
                    let mut path = vec![e];
                    let mut w = b.edges[e].1;
                    while ins[w] == 1 && adj[w].len() == 1 && path.len() <= b.edges.len() {
                        path.push(adj[w][0]);
                        w = b.edges[adj[w][0]].1;
                    }
                    b.paths.push(path);
                }
            }
        }
    }
    b.contigs = b
        .paths
        .iter()
        .map(|path| {
            let mut s = path.first().map(|&e| b.nodes[b.edges[e].0].clone()).unwrap_or_default();
            s.extend(path.iter().filter_map(|&e| b.kmers[e].chars().last()));
            s
        })
        .collect();
    b
}

/// How much of the original the contigs give back: (letters covered by contigs found in it
/// letter for letter, contigs that are found nowhere in it).
pub fn compare(dna: &str, contigs: &[String]) -> (usize, usize) {
    let mut covered = vec![false; dna.len()];
    let mut strangers = 0;
    for c in contigs {
        match dna.find(c.as_str()) {
            Some(at) => covered[at..at + c.len()].iter_mut().for_each(|x| *x = true),
            None => strangers += 1,
        }
    }
    (covered.iter().filter(|&&x| x).count(), strangers)
}

struct Picture<'a> {
    dna: &'a str,
    built: &'a Built,
    /// The nodes in the order the walk first meets them, and each node's place in that order.
    order: Vec<usize>,
    place: Vec<usize>,
    /// The links in the order walked, each with its contig.
    walk: Vec<(usize, usize)>,
}

impl Picture<'_> {
    /// The graph with the first `lit` links of the walk coloured.
    fn graph(&self, lit: usize, contigs: bool) -> Vec<Shape> {
        let b = self.built;
        let shown = self.order.len().min(NODES_DRAWN);
        let mut seen = vec![usize::MAX; b.nodes.len()];
        for &(e, c) in self.walk.iter().take(lit) {
            for v in [b.edges[e].0, b.edges[e].1] {
                if seen[v] == usize::MAX {
                    seen[v] = c;
                }
            }
        }
        let mut v = Vec::new();
        let small = shown <= 36;
        for (i, &node) in self.order.iter().take(shown).enumerate() {
            let a = std::f32::consts::TAU * i as f32 / shown.max(1) as f32;
            let color = if seen[node] == usize::MAX { DIM } else { PALETTE[seen[node] % PALETTE.len()] };
            let mut d = Shape::dot(format!("n{node}"), 0.85 * a.sin(), 0.08 + 0.6 * a.cos(), if small { 0.03 } else { 0.014 }, color).info(format!("Node {}: {} letters shared by the words that meet here.", b.nodes[node], b.nodes[node].len()));
            if small {
                d = d.label(b.nodes[node].clone());
            }
            v.push(d);
        }
        for (i, &(e, c)) in self.walk.iter().enumerate().take(LINKS_DRAWN) {
            let (from, to) = b.edges[e];
            if self.place[from] < shown && self.place[to] < shown {
                v.push(Shape::link(format!("e{e}"), format!("n{from}"), format!("n{to}"), if i < lit { PALETTE[c % PALETTE.len()] } else { DIM }));
            }
        }
        if b.nodes.len() > shown {
            v.push(Shape::text("tn", 0.0, 0.78, format!("The first {shown} of {} nodes", b.nodes.len())).info("The graph is too big to draw whole; the rest is worked out all the same."));
        }
        if contigs {
            let n = self.dna.len();
            v.push(segment("o", self.dna, 0, n, -0.82, format!("The original, {n} letters, for comparison.")));
            let mut free = 0;
            for (c, contig) in b.contigs.iter().enumerate().take(6) {
                let (at, info) = match self.dna.find(contig.as_str()) {
                    Some(at) => (at, format!("Contig {}: {} letters, found letter for letter at base {} of the original.", c + 1, contig.len(), at + 1)),
                    None => (0, format!("Contig {}: {} letters, found nowhere in the original as it stands.", c + 1, contig.len())),
                };
                let fits: String = contig.chars().take(n.saturating_sub(at)).collect();
                if at >= free && !fits.is_empty() {
                    v.push(segment(&format!("g{c}_"), &fits, at, n, -0.93, info));
                    free = at + fits.len();
                }
            }
        }
        v
    }
}

impl Process for Assembly {
    fn key(&self) -> &'static str {
        "assembly"
    }
    fn name(&self) -> &'static str {
        mark("Genome assembly")
    }
    fn about(&self) -> &'static str {
        mark("Short reads are cut into overlapping words, the words are chained into a graph, and one walk through it spells the sequence back.")
    }
    fn group(&self) -> Group {
        Group::Data
    }
    fn example(&self) -> &'static str {
        "GGAATGTAGCGCTAGGTGGTTCGTTCTTGGCGGAGTTGCGGCTATAGCAGCGTCACGAAT"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let n = dna.len();
        let k = params.whole(self, "k").clamp(3, 12);
        let count = params.whole(self, "reads").clamp(6, 40);
        if n < k {
            let note = format!("This DNA has {n} letters, too few to assemble: with words of k = {k} letters it takes at least {k} letters, and a few dozen to see the graph. Please give a longer sequence or a smaller k.");
            let sketch = vec![segment("o", dna, 0, n, 0.0, format!("The DNA given, {n} letters."))];
            return Run { process: "assembly".into(), dna: dna.to_string(), steps: vec![step("short", note).a(dna).sketch(sketch)], out: obj! { "too_short" => true, "needed" => k } };
        }
        let len = read_length(n, k);
        let placed = simulate(dna, count, len);
        let reads: Vec<String> = placed.iter().map(|(_, r)| r.clone()).collect();
        let built = assemble(&reads, k);
        let mut depth = vec![0usize; n];
        for &(s, _) in &placed {
            depth[s..s + len].iter_mut().for_each(|d| *d += 1);
        }
        let uncovered = depth.iter().filter(|&&d| d == 0).count();
        let coverage = (count * len) as f64 / n as f64;
        let chart = Chart {
            title: "How many reads cover each base".into(),
            x: "base".into(),
            y: "reads".into(),
            lines: vec![("coverage".into(), [100, 160, 250], depth.iter().enumerate().map(|(i, &d)| ((i + 1) as f64, d as f64)).collect())],
            ..Default::default()
        };
        let walk: Vec<(usize, usize)> = built.paths.iter().enumerate().flat_map(|(c, p)| p.iter().map(move |&e| (e, c))).collect();
        let mut order = Vec::new();
        let mut place = vec![usize::MAX; built.nodes.len()];
        for &(e, _) in &walk {
            for v in [built.edges[e].0, built.edges[e].1] {
                if place[v] == usize::MAX {
                    place[v] = order.len();
                    order.push(v);
                }
            }
        }
        let pic = Picture { dna, built: &built, order, place, walk };
        let mut steps = Vec::new();

        let mut sk = vec![segment("o", dna, 0, n, 0.9, format!("The original DNA, {n} letters. The assembler never sees it, only the reads."))];
        let spans: Vec<(usize, usize)> = placed.iter().map(|&(s, _)| (s, s + len)).collect();
        for (r, (&(s, _), row)) in placed.iter().zip(rows(&spans)).enumerate().filter(|(_, (_, row))| *row < 30) {
            let mid = (xpos(s, n) + xpos(s + len - 1, n)) / 2.0;
            sk.push(Shape::block(format!("r{r}"), mid, 0.8 - row as f32 * 0.055, (0.92 * len as f32 / n as f32).max(0.004), 0.02, [100, 160, 250]).label(format!("{}", r + 1)).info(format!("Read {}: bases {} to {}, without errors.", r + 1, s + 1, s + len)));
        }
        steps.push(
            step(
                "reads",
                format!(
                    "{count} reads of {len} letters are taken from the DNA ({n} letters). They are simulated and free of errors: the first lies at the start, the second at the end, the others at seeded random places. Together they cover each base {coverage:.1} times on average; {uncovered} bases are covered by no read."
                ),
            )
            .a(dna)
            .b(reads.first().cloned().unwrap_or_default())
            .nums(vec![coverage, uncovered as f64])
            .sketch(sk)
            .chart(chart.clone()),
        );
        let windows = count * (len + 1 - k);
        let first_words: Vec<&str> = reads.first().map(|r| (0..=r.len() - k).take(6).map(|i| &r[i..i + k]).collect()).unwrap_or_default();
        steps.push(
            step(
                "kmers",
                format!(
                    "Every read is cut into all its words of k = {k} letters, each one shifted by one letter from the last: {windows} words in all, {} of them different. Where the reads came from is forgotten; only the words are kept.",
                    built.kmers.len()
                ),
            )
            .a(reads.first().cloned().unwrap_or_default())
            .b(first_words.join(" "))
            .nums(vec![windows as f64, built.kmers.len() as f64])
            .sketch(pic.graph(0, false).into_iter().filter(|s| matches!(s, Shape::Dot { .. } | Shape::Text { .. })).collect()),
        );
        steps.push(
            step(
                "graph",
                format!(
                    "The de Bruijn graph: each word is a link from its first {} letters to its last {}. That gives {} nodes and {} links. {} nodes have more than one way in or out: there a stretch of {} letters occurs more than once, and the walk will have to choose.",
                    k - 1,
                    k - 1,
                    built.nodes.len(),
                    built.edges.len(),
                    built.branching,
                    k - 1
                ),
            )
            .nums(vec![built.nodes.len() as f64, built.edges.len() as f64, built.branching as f64])
            .sketch(pic.graph(0, false)),
        );
        let total = pic.walk.len();
        let chunks = total.clamp(1, 8);
        for c in 1..=chunks {
            let lit = total * c / chunks;
            let (cur, so_far) = pic.walk.get(lit.saturating_sub(1)).map_or((0, String::new()), |&(_, ci)| {
                let done = pic.walk.iter().take(lit).filter(|&&(_, x)| x == ci).count();
                (ci, built.contigs[ci].chars().take(k - 1 + done).collect())
            });
            let tail: String = so_far.chars().skip(so_far.len().saturating_sub(40)).collect();
            let how = if built.eulerian { "The walk uses every link exactly once (an Eulerian walk) and adds one letter per link" } else { "No walk can use every link once here, so only the stretches between forks are followed, one letter per link" };
            steps.push(
                step("walk", format!("{how}. {lit} of {total} links are done; contig {} is {} letters long so far and ends in {tail}.", cur + 1, so_far.len()))
                    .at(lit)
                    .a(so_far)
                    .nums(vec![lit as f64, total as f64])
                    .sketch(pic.graph(lit, false)),
            );
        }
        let longest = built.contigs.iter().map(String::len).max().unwrap_or(0);
        let lengths: Vec<String> = built.contigs.iter().take(8).map(|c| c.len().to_string()).collect();
        steps.push(
            step(
                "contigs",
                format!(
                    "The walk spelled {} contig{}: {} letters{}. A contig is a stretch the reads put together without a doubt{}.",
                    built.contigs.len(),
                    if built.contigs.len() == 1 { "" } else { "s" },
                    lengths.join(", "),
                    if built.contigs.len() > 8 { " and more" } else { "" },
                    if built.eulerian && built.branching > 0 { "; here the walk had choices at the forks, and this is only one of the possible walks" } else { "" }
                ),
            )
            .a(built.contigs.first().cloned().unwrap_or_default())
            .nums(vec![built.contigs.len() as f64, longest as f64])
            .sketch(pic.graph(total, true)),
        );
        let identical = built.contigs.len() == 1 && built.contigs[0] == dna;
        let (covered, strangers) = compare(dna, &built.contigs);
        let identity = 100.0 * covered as f64 / n as f64;
        let verdict = if identical {
            format!("The contig is the original, letter for letter: {n} of {n}, 100 % identity. No stretch of {} letters repeats, so the walk had no choice to make.", k - 1)
        } else {
            let why = match (uncovered > 0, built.branching > 0) {
                (true, true) => format!("Both things that break an assembly happened: {uncovered} bases were in no read, and {} nodes are forks made by repeats of {} letters.", built.branching, k - 1),
                (true, false) => format!("The reads left {uncovered} bases uncovered, and the graph falls apart at each gap."),
                (false, true) => format!("Repeats broke it: {} nodes are forks, because a stretch of {} letters occurs more than once. A larger k steps over short repeats.", built.branching, k - 1),
                (false, false) => "The sequence closes on itself in the graph, so the walk has no certain place to start.".to_string(),
            };
            format!("Compared with the original: contigs found in it letter for letter cover {covered} of {n} bases ({identity:.0} %); {strangers} contigs are found nowhere in it. {why}")
        };
        steps.push(step("compare", verdict.clone()).a(dna).b(built.contigs.first().cloned().unwrap_or_default()).nums(vec![identity, strangers as f64]).sketch(pic.graph(total, true)).chart(chart.clone()));
        steps.push(
            step("done", format!("Assembly with k = {k}: {} words, {} nodes, {} contig{}, the longest {longest} letters. Real assemblers work the same way, and add what is left out here: reading errors, both strands, and read pairs to bridge repeats.", built.kmers.len(), built.nodes.len(), built.contigs.len(), if built.contigs.len() == 1 { "" } else { "s" }))
                .a(built.contigs.first().cloned().unwrap_or_default())
                .sketch(pic.graph(total, true))
                .chart(chart),
        );
        let out = obj! {
            "k" => k,
            "reads" => count,
            "read_length" => len,
            "coverage" => coverage,
            "uncovered_bases" => uncovered,
            "kmers" => built.kmers.len(),
            "nodes" => built.nodes.len(),
            "links" => built.edges.len(),
            "forks" => built.branching,
            "eulerian" => built.eulerian,
            "contigs" => Json::Array(built.contigs.iter().take(50).map(|c| Json::from(c.as_str())).collect()),
            "contig_count" => built.contigs.len(),
            "longest" => longest,
            "identical" => identical,
            "identity_percent" => identity,
            "simulated" => "The reads are simulated without errors from a seeded generator.",
        };
        Run { process: "assembly".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_reads(dna: &str, len: usize) -> Vec<String> {
        (0..=dna.len() - len).map(|i| dna[i..i + len].to_string()).collect()
    }

    #[test]
    fn the_example_comes_back_whole() {
        let dna = Assembly.example();
        let r = Assembly.run(dna, &Params::default());
        assert_eq!(r.out.get("identical"), Some(&Json::Bool(true)), "{:?}", r.out);
        let reads: Vec<String> = simulate(dna, 16, read_length(dna.len(), 7)).into_iter().map(|(_, r)| r).collect();
        let b = assemble(&reads, 7);
        assert_eq!(b.contigs, vec![dna.to_string()]);
        assert_eq!(b.nodes.len(), dna.len() - 5);
        assert_eq!(b.edges.len(), dna.len() - 6);
        assert!(b.eulerian && b.branching == 0);
    }

    #[test]
    fn a_small_k_is_broken_by_repeats() {
        let dna = Assembly.example();
        let mut p = Params::default();
        p.set_number("k", 3.0);
        let r = Assembly.run(dna, &p);
        assert_eq!(r.out.get("identical"), Some(&Json::Bool(false)));
        assert!(assemble(&all_reads(dna, 20), 3).branching > 0);
    }

    #[test]
    fn a_walk_uses_every_link_once() {
        // Without a repeat the walk is the sequence; with ATG three times every link is still used once.
        let b = assemble(&all_reads("ACGTCA", 6), 3);
        assert_eq!(b.contigs, vec!["ACGTCA".to_string()]);
        let b = assemble(&all_reads("TAATGCCATGGGATGTT", 17), 3);
        let mut used: Vec<usize> = b.paths.iter().flatten().copied().collect();
        used.sort_unstable();
        assert_eq!(used, (0..b.edges.len()).collect::<Vec<_>>());
        for c in &b.contigs {
            assert!(c.len() >= 3);
        }
    }

    #[test]
    fn a_gap_in_the_reads_gives_two_contigs() {
        let dna = Assembly.example();
        let reads = vec![dna[..25].to_string(), dna[35..].to_string()];
        let b = assemble(&reads, 7);
        assert_eq!(b.contigs.len(), 2);
        assert_eq!(compare(dna, &b.contigs), (50, 0));
    }

    #[test]
    fn too_short_says_so() {
        let r = Assembly.run("AC", &Params::default());
        assert_eq!(r.steps.len(), 1);
        assert!(r.steps[0].note.contains("too few"));
    }
}
