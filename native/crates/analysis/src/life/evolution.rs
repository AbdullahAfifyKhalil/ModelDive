//! Evolution in a population: the Wright–Fisher model. A population of N copies of the DNA, one
//! variant (a real single-letter change, classified by translating before and after) at a low
//! share, and every generation drawn anew: each of the N copies of the next generation picks its
//! parent at random, a carrier of the variant counting 1 + s times as much as another. The draws
//! come from a seeded generator, so the same input always gives the same history; the last step
//! holds the result against the textbook expectations (the starting share for a neutral variant,
//! Kimura's formula with selection).

use super::{mark, step, Chart, Group, Param, Params, Process, Rng, Shape};
use crate::bio5::{self, Run};
use modeldive_core::obj;

pub struct Evolution;

const PARAMS: &[Param] = &[
    Param::whole("population", mark("Population"), "Evolution only: how many copies of the DNA the population holds.", 100.0, 10.0, 500.0),
    Param::number("selection", mark("Selection"), "Evolution only: the advantage s of the variant; a carrier leaves 1 + s times as many copies (0 = neutral, below 0 = harmful).", 0.05, -0.2, 0.5),
    Param::whole("generations", mark("Generations"), "Evolution only: how many generations to follow at most.", 100.0, 10.0, 200.0),
];

/// How many populations are run side by side for the comparison of the last step.
const REPLICAS: usize = 100;
const ORIGINAL: [u8; 3] = [110, 150, 220];
const VARIANT: [u8; 3] = [245, 150, 70];

/// The share of the variant after selection and mutation, before the random draw: carriers count
/// 1 + s, and a share `mu` of each kind turns into the other.
pub fn expected_share(p: f64, s: f64, mu: f64) -> f64 {
    let sel = p * (1.0 + s) / (1.0 + p * s);
    (sel * (1.0 - mu) + (1.0 - sel) * mu).clamp(0.0, 1.0)
}

/// One generation: N copies drawn, each a carrier with chance `expected_share`. Returns the new
/// number of carriers.
pub fn next_generation(k: usize, n: usize, s: f64, mu: f64, rng: &mut Rng) -> usize {
    if n == 0 {
        return 0;
    }
    let q = expected_share(k as f64 / n as f64, s, mu);
    (0..n).filter(|_| rng.unit() < q).count()
}

/// The carriers generation by generation, from `k0` of `n`, until the variant is fixed or lost
/// (without mutation) or `generations` have passed. The first entry is the start.
pub fn history(n: usize, k0: usize, s: f64, mu: f64, generations: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng::new(seed);
    let mut k = k0.min(n);
    let mut out = vec![k];
    for _ in 0..generations {
        if mu <= 0.0 && (k == 0 || k == n) {
            break;
        }
        k = next_generation(k, n, s, mu, &mut rng);
        out.push(k);
    }
    out
}

/// Kimura's chance that a variant at share `p` in a population of `n` copies is fixed in the end
/// (the diffusion approximation for one copy per individual); for s = 0 it is `p` itself.
pub fn kimura(p: f64, n: usize, s: f64) -> f64 {
    let a = 2.0 * n as f64 * s;
    if a.abs() < 1e-9 {
        return p;
    }
    ((1.0 - (-a * p).exp()) / (1.0 - (-a).exp())).clamp(0.0, 1.0)
}

/// A number from the letters, so that the same DNA always meets the same chance.
fn seed_of(dna: &str, n: usize) -> u64 {
    dna.bytes().fold(0xcbf2_9ce4_8422_2325u64 ^ n as u64, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

fn window(seq: &str, at: usize, width: usize) -> (usize, String) {
    let from = at.saturating_sub(width / 2).min(seq.len().saturating_sub(width));
    (from, seq.chars().skip(from).take(width).collect())
}

struct Scene {
    n: usize,
    order: Vec<usize>,
    cols: usize,
    rows: usize,
    from: usize,
    at: usize,
    before: String,
    after: String,
}

impl Scene {
    fn draw(&self, k: usize, generation: usize) -> Vec<Shape> {
        let apart = 1.8 / self.before.len().max(12) as f32;
        let mark_x = -0.9 + (self.at - self.from) as f32 * apart;
        let mut v = vec![
            Shape::block("changed", mark_x, 0.78, apart * 0.45, 0.16, [250, 230, 120]).info(format!("Letter {} of the DNA: the one place where the variant differs from the original.", self.at + 1)),
            Shape::strand("o", self.before.clone(), 0.86, format!("The original DNA, from letter {}.", self.from + 1)).from(-0.9, apart),
            Shape::strand("v", self.after.clone(), 0.7, format!("The variant, from letter {}: one letter is different.", self.from + 1)).from(-0.9, apart),
            Shape::text("gen", -0.6, 0.52, format!("generation {generation}")).info("How many generations have passed."),
            Shape::text("share", 0.4, 0.52, format!("variant: {k} of {}", self.n)).info("How many copies in the population carry the variant now."),
        ];
        let (w, h) = (1.8 / self.cols as f32, 1.3 / self.rows.max(1) as f32);
        let r = (w.min(h) * 0.36).clamp(0.008, 0.035);
        let mut carrier = vec![false; self.n];
        for &i in self.order.iter().take(k) {
            carrier[i] = true;
        }
        for (i, &c) in carrier.iter().enumerate() {
            let (x, y) = (-0.9 + (i % self.cols) as f32 * w + w / 2.0, 0.4 - (i / self.cols) as f32 * h - h / 2.0);
            v.push(Shape::dot(format!("p{i}"), x, y, r, if c { VARIANT } else { ORIGINAL }).info(if c { "One copy of the DNA that carries the variant." } else { "One copy of the DNA with the original letter." }));
        }
        v
    }
}

fn chart(shares: &[f64], drift_free: &[f64], upto: usize) -> Chart {
    let line = |v: &[f64]| v.iter().take(upto + 1).enumerate().map(|(g, &p)| (g as f64, p)).collect::<Vec<_>>();
    Chart {
        title: "Share of the variant".into(),
        x: "generation".into(),
        y: "share".into(),
        lines: vec![("this population".into(), VARIANT, line(shares)), ("selection alone, no chance".into(), [150, 156, 170], line(drift_free))],
        points: vec![(0.0, 0.0, [150, 156, 170]), (0.0, 1.0, [150, 156, 170])],
        mark: Some(upto as f64),
    }
}

impl Process for Evolution {
    fn key(&self) -> &'static str {
        "evolution"
    }
    fn name(&self) -> &'static str {
        mark("Evolution in a population")
    }
    fn about(&self) -> &'static str {
        mark("One changed letter starts in a few copies of a population; chance and selection decide, generation by generation, whether it takes over or disappears.")
    }
    fn group(&self) -> Group {
        Group::Cell
    }
    fn example(&self) -> &'static str {
        "ATGGCTAAAGAACTGGTTCGTCAGCTGGAAGAAGCTCTGAAACGTGGTGATCCGGTTTAA"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let n = params.whole(self, "population").clamp(10, 500);
        let s = params.number(self, "selection");
        let generations = params.whole(self, "generations").clamp(10, 200);
        let seed = seed_of(dna, n);
        let mut rng = Rng::new(seed);

        // The variant: one letter changed at a seeded place, both versions really translated.
        let at = rng.below(dna.len());
        let Ok(m) = bio5::mutate(dna, "substitution", at + 1, None) else {
            return Run { dna: dna.to_string(), steps: vec![step("none", "This sequence has no letter that can be changed, so there is no variant to follow. Give at least one of A, C, G, T.").a(dna)], ..Default::default() };
        };
        let (old, new) = (dna[at..at + 1].to_string(), m.after_dna[at..at + 1].to_string());
        let k0 = (n / 10).max(1);
        let p0 = k0 as f64 / n as f64;

        let counts = history(n, k0, s, 0.0, generations, seed ^ 0x5eed);
        let shares: Vec<f64> = counts.iter().map(|&k| k as f64 / n as f64).collect();
        let mut drift_free = vec![p0];
        for g in 1..shares.len() {
            drift_free.push(expected_share(drift_free[g - 1], s, 0.0));
        }
        let last = counts.len() - 1;
        let end = counts[last];
        let fate = if end == n { "fixed" } else if end == 0 { "lost" } else { "still both" };

        // A dot keeps its place; which dots carry the variant follows a seeded order.
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let cols = ((n as f64 * 1.6).sqrt().ceil() as usize).max(1);
        let (from, before) = window(dna, at, 30);
        let (_, after) = window(&m.after_dna, at, 30);
        let scene = Scene { n, order, cols, rows: n.div_ceil(cols), from, at, before, after };

        let mut steps = vec![
            step("population", format!("A population holds {n} copies of this DNA, {} letters each. Every generation the whole population is replaced: each new copy picks its parent at random. This is the Wright–Fisher model, and the random picks are simulated with a fixed seed, so the run is the same every time.", dna.len()))
                .a(dna)
                .nums(vec![0.0, 0.0])
                .sketch(scene.draw(0, 0)),
            step("variant", format!("In one copy letter {} changes from {old} to {new}. Translated before and after, the protein goes from {} to {} amino acids. {}", at + 1, m.before_protein.chars().count(), m.after_protein.chars().count(), m.class.about()))
                .at(at)
                .a(dna)
                .b(m.after_dna.clone())
                .span(at, at + 1, "site")
                .nums(vec![0.0, 1.0 / n as f64])
                .sketch(scene.draw(1, 0)),
            step("start", format!("We start watching when {k0} of the {n} copies carry the variant, a share of {:.1}%. A carrier leaves 1 + s = {:.2} times as many copies as another ({}). No new mutations happen during the run.", p0 * 100.0, 1.0 + s, if s > 0.0 { "the variant helps" } else if s < 0.0 { "the variant harms" } else { "the variant is neutral" }))
                .at(at)
                .a(dna)
                .b(m.after_dna.clone())
                .nums(vec![0.0, p0])
                .sketch(scene.draw(k0, 0))
                .chart(chart(&shares, &drift_free, 0)),
        ];

        let chunk = last.div_ceil(24).max(1);
        let mut g = 0;
        while g < last {
            let to = (g + chunk).min(last);
            let (a, b) = (counts[g], counts[to]);
            let q = expected_share(a as f64 / n as f64, s, 0.0);
            let moved = if b > a { "rose" } else if b < a { "fell" } else { "stayed" };
            let why = if chunk == 1 {
                format!("Selection alone would have given {:.1} carriers; the draw of {n} gave {b}. The difference is chance, called genetic drift.", q * n as f64)
            } else {
                format!("Selection alone would stand at {:.1}% by now; the rest is chance, called genetic drift.", drift_free[to] * 100.0)
            };
            steps.push(
                step("generation", format!("Generation {to}: the variant {moved} from {a} to {b} of {n} copies ({:.1}%). {why}", shares[to] * 100.0))
                    .at(at)
                    .a(dna)
                    .b(m.after_dna.clone())
                    .nums(vec![to as f64, shares[to]])
                    .sketch(scene.draw(b, to))
                    .chart(chart(&shares, &drift_free, to)),
            );
            g = to;
        }

        let verdict = match fate {
            "fixed" => format!("After {last} generations every one of the {n} copies carries the variant: it is fixed. The original letter {old} is gone from this population."),
            "lost" => format!("After {last} generations no copy carries the variant any more: it is lost, and the population is back to the original letter {old}."),
            _ => format!("After {last} generations both letters are still there: {end} of {n} copies ({:.1}%) carry the variant. More generations would settle it one way or the other.", shares[last] * 100.0),
        };
        steps.push(step("outcome", verdict).at(at).a(dna).b(m.after_dna.clone()).nums(vec![last as f64, shares[last]]).sketch(scene.draw(end, last)).chart(chart(&shares, &drift_free, last)));

        // The same start many times over, against the textbook.
        let (mut fixed, mut lost) = (0usize, 0usize);
        for r in 0..REPLICAS {
            let h = history(n, k0, s, 0.0, generations, seed.wrapping_add(1 + r as u64));
            match h.last() {
                Some(&k) if k == n => fixed += 1,
                Some(0) => lost += 1,
                _ => {}
            }
        }
        let open = REPLICAS - fixed - lost;
        let theory = kimura(p0, n, s);
        let rule = if s == 0.0 {
            format!("For a neutral variant the textbook says the chance of fixation equals the starting share, {:.1}%.", p0 * 100.0)
        } else {
            format!("With selection, Kimura's formula (1 − e^(−2Nsp)) / (1 − e^(−2Ns)) gives a chance of fixation of {:.1}%; a neutral variant would have had its starting share, {:.1}%.", theory * 100.0, p0 * 100.0)
        };
        steps.push(
            step("expectation", format!("{rule} Simulated {REPLICAS} times from the same start: fixed in {fixed}, lost in {lost}, undecided after {generations} generations in {open}. One population is one throw of the dice; the formula describes many."))
                .at(at)
                .a(dna)
                .b(m.after_dna.clone())
                .nums(vec![theory, fixed as f64 / REPLICAS as f64])
                .sketch(scene.draw(end, last))
                .chart(chart(&shares, &drift_free, last)),
        );

        let out = obj! {
            "population" => n,
            "selection" => s,
            "generations_run" => last,
            "position" => at + 1,
            "from" => old.as_str(),
            "to" => new.as_str(),
            "class" => m.class.key(),
            "start_share" => p0,
            "final_share" => shares[last],
            "fate" => fate,
            "fixation_chance_theory" => theory,
            "replicas" => REPLICAS,
            "replicas_fixed" => fixed,
            "replicas_lost" => lost,
            "mutation_rate" => 0.0,
        };
        Run { process: "evolution".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_share_stays_near_the_start_on_average() {
        // E[p'] = p when s = 0: the mean over many populations after 20 generations is still 0.2.
        let (n, k0, runs) = (50usize, 10usize, 2000u64);
        let mean: f64 = (0..runs).map(|r| history(n, k0, 0.0, 0.0, 20, r + 1).last().map_or(0.0, |&k| k as f64 / n as f64)).sum::<f64>() / runs as f64;
        assert!((mean - 0.2).abs() < 0.03, "{mean}");
    }

    #[test]
    fn fixation_matches_the_textbook() {
        let fixed = |s: f64| {
            let runs = 2000u64;
            (0..runs).filter(|r| history(40, 4, s, 0.0, 5000, r + 7).last() == Some(&40)).count() as f64 / runs as f64
        };
        // Neutral: the starting share, 4 of 40.
        assert_eq!(kimura(0.1, 40, 0.0), 0.1);
        assert!((fixed(0.0) - 0.1).abs() < 0.03, "{}", fixed(0.0));
        // Selected: (1 − e^−0.8) / (1 − e^−8) = 0.5508.
        let k = kimura(0.1, 40, 0.1);
        assert!((k - 0.5508).abs() < 1e-3, "{k}");
        assert!((fixed(0.1) - k).abs() < 0.06, "{}", fixed(0.1));
        assert!(kimura(0.1, 40, -0.1) < 0.1);
    }

    #[test]
    fn selection_and_mutation_move_the_share_as_the_formula_says() {
        // p = 0.5, s = 0.5: 0.5·1.5 / 1.25 = 0.6.
        assert!((expected_share(0.5, 0.5, 0.0) - 0.6).abs() < 1e-12);
        assert_eq!(expected_share(0.3, 0.0, 0.0), 0.3);
        // Mutation both ways at 10%: 0.3·0.9 + 0.7·0.1 = 0.34, and a lost variant comes back.
        assert!((expected_share(0.3, 0.0, 0.1) - 0.34).abs() < 1e-12);
        assert!(history(100, 0, 0.0, 0.05, 30, 3).last().is_some_and(|&k| k > 0));
        // Without mutation, lost stays lost and fixed stays fixed.
        assert_eq!(history(100, 0, 0.3, 0.0, 30, 3), vec![0]);
        assert_eq!(history(100, 100, -0.2, 0.0, 30, 3), vec![100]);
    }

    #[test]
    fn the_variant_is_one_real_letter() {
        let r = Evolution.run(Evolution.example(), &Params::default());
        let v = r.steps.iter().find(|s| s.stage == "variant").unwrap();
        assert_eq!(v.a.len(), v.b.len());
        assert_eq!(v.a.chars().zip(v.b.chars()).filter(|(a, b)| a != b).count(), 1);
        assert!(r.steps.len() >= 6 && r.steps.len() <= 40, "{}", r.steps.len());
        assert_eq!(r.steps.last().map(|s| s.stage), Some("expectation"));
    }
}
