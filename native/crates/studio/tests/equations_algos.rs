//! Every algorithm's Equations cards add up, at several steps of its sample run, and the report of
//! how far each family goes: its own equation, what the step did to the data, or only its cost.

use std::collections::BTreeMap;

use modeldive_analysis::algo;
use modeldive_studio::views::eqflow::{self, algos::{self, Depth, Now}};

#[test]
fn every_algorithm_has_cards_that_add_up() {
    std::panic::set_hook(Box::new(|i| if !format!("{i}").contains("crates/analysis") { eprintln!("{i}") }));
    let reg = algo::Registry::load(None);
    let mut by: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let (mut total, mut own, mut cost, mut wrong) = ([0usize; 3], Vec::new(), Vec::new(), Vec::new());
    for x in reg.entries.iter().filter(|x| x.implemented()) {
        let input = algo::sample(x);
        let run = algo::run(x, &input, 400);
        let n = run.steps.len();
        let mut best = Depth::Cost;
        let mut at = vec![0, 1, 2, n / 3, n / 2, n * 3 / 4, n.saturating_sub(2), n.saturating_sub(1)];
        at.retain(|k| *k < n.max(1));
        at.sort_unstable();
        at.dedup();
        for k in at {
            let s = algos::stages(&Now::of(x, &input, &run, k, 16));
            if let Err(e) = eqflow::audit(&s) {
                wrong.push(format!("{} step {k}: {e}", x.id));
            }
            best = best.max(algos::depth(&s));
        }
        by.entry(x.family.clone()).or_default()[best as usize] += 1;
        total[best as usize] += 1;
        match best {
            Depth::Own => own.push(x.id.clone()),
            Depth::Cost => cost.push(x.id.clone()),
            _ => {}
        }
    }
    println!("cost only / the step's data / its own equation");
    by.iter().for_each(|(f, c)| println!("{f}: {} / {} / {}", c[0], c[1], c[2]));
    println!("all: {total:?}\nown: {}\ncost only: {}", own.join(" "), cost.join(" "));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
    // Those with an equation of their own keep it.
    for id in ["levenshtein", "lcs", "needleman-wunsch", "smith-waterman", "bio.needleman_wunsch", "bio.smith_waterman", "floyd-warshall", "knapsack-01", "matrix-chain", "pagerank", "euclid-gcd", "integer-sqrt", "newton", "bisection", "euler-method", "horner", "dft", "pascal-binomial", "catalan-dp", "fibonacci-memo", "kadane", "game-of-life", "k-means", "monte-carlo-pi", "fenwick-tree", "binary-search", "gray-code", "lamport-clocks", "huffman", "bellman-ford", "dijkstra", "bfs", "rsa-toy", "diffie-hellman-toy", "elgamal-toy", "mod-inverse", "crt", "josephus", "luhn", "tower-of-hanoi", "option-greeks"] {
        assert!(own.iter().any(|o| o == id), "{id} lost its own equation");
    }
}
