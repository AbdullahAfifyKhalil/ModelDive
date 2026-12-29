//! Differential expression: which genes are read more, or less, after a treatment. The count
//! table is SIMULATED from a seeded generator (the DNA only seeds it), with a few genes truly
//! changed, so that what the statistics call can be compared with the truth. The statistics are
//! real: counts per million, log2 fold change, Welch's t-test with an exact p-value from the
//! incomplete beta function, and the Benjamini–Hochberg adjustment.

use super::{mark, step, Chart, Group, Param, Params, Process, Rng, Shape};
use crate::bio5::Run;
use modeldive_core::{obj, Json};

pub struct Expression;

const PARAMS: &[Param] = &[
    Param::whole("genes", mark("Genes"), "Differential expression only: how many genes the simulated table has.", 24.0, 8.0, 40.0),
    Param::number("effect", mark("True change (log2)"), "Differential expression only: how strongly the truly changed genes change, as a log2 fold (1 = doubled, 0 = nothing changes).", 2.0, 0.0, 4.0),
];

/// Samples per group.
const REPS: usize = 3;
/// The spread of the simulated counts beyond pure counting noise (variance = mean + DISPERSION × mean²).
const DISPERSION: f64 = 0.05;
/// A gene is called when its adjusted p-value is below this.
const FDR: f64 = 0.05;

// ---------------------------------------------------------------- the statistics

/// The natural logarithm of the gamma function (Lanczos, g = 7).
pub fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let t = x + 7.5;
    let mut a = C[0];
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// The continued fraction of the incomplete beta function (modified Lentz).
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let guard = |v: f64| if v.abs() < TINY { TINY } else { v };
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 / guard(1.0 - qab * x / qap);
    let mut h = d;
    for m in 1..=400 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 / guard(1.0 + aa * d);
        c = guard(1.0 + aa / c);
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 / guard(1.0 + aa * d);
        c = guard(1.0 + aa / c);
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// The regularised incomplete beta function I_x(a, b).
pub fn beta_inc(a: f64, b: f64, x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) { front * beta_fraction(a, b, x) / a } else { 1.0 - front * beta_fraction(b, a, 1.0 - x) / b }
}

/// The two-sided p-value of Student's t with `df` degrees of freedom.
pub fn t_p_value(t: f64, df: f64) -> f64 {
    if !t.is_finite() {
        return if t.is_nan() { 1.0 } else { 0.0 };
    }
    if df <= 0.0 || !df.is_finite() {
        return 1.0;
    }
    beta_inc(df / 2.0, 0.5, df / (df + t * t)).clamp(0.0, 1.0)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// The sample variance (n − 1 below).
fn variance(v: &[f64]) -> f64 {
    let m = mean(v);
    if v.len() < 2 { 0.0 } else { v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (v.len() - 1) as f64 }
}

/// Welch's t-test for two groups with unequal spread: (t, degrees of freedom, two-sided p).
pub fn welch(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let (va, vb) = (variance(a) / a.len().max(1) as f64, variance(b) / b.len().max(1) as f64);
    let diff = mean(b) - mean(a);
    let se2 = va + vb;
    if se2 <= 1e-24 {
        // No spread at all: nothing can be said unless the groups differ, and then nothing else can.
        return if diff.abs() < 1e-12 { (0.0, 0.0, 1.0) } else { (f64::INFINITY.copysign(diff), 0.0, 0.0) };
    }
    let t = diff / se2.sqrt();
    let df = se2 * se2 / (va * va / (a.len() as f64 - 1.0).max(1.0) + vb * vb / (b.len() as f64 - 1.0).max(1.0)).max(1e-300);
    (t, df, t_p_value(t, df))
}

/// Benjamini–Hochberg: the adjusted p-values, in the order given.
pub fn benjamini_hochberg(p: &[f64]) -> Vec<f64> {
    let m = p.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]).then(a.cmp(&b)));
    let mut out = vec![1.0; m];
    let mut low: f64 = 1.0;
    for rank in (0..m).rev() {
        low = low.min(p[order[rank]] * m as f64 / (rank + 1) as f64);
        out[order[rank]] = low;
    }
    out
}

// ---------------------------------------------------------------- the simulation

/// A draw from the gamma distribution with this shape (≥ 1) and mean 1 (Marsaglia and Tsang).
fn gamma_mean_one(rng: &mut Rng, shape: f64) -> f64 {
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    for _ in 0..200 {
        let x = rng.normal();
        let v = (1.0 + c * x).powi(3);
        if v > 0.0 && rng.unit().max(1e-300).ln() < 0.5 * x * x + d - d * v + d * v.ln() {
            return d * v / shape;
        }
    }
    1.0
}

/// A count around `mean`: exact Poisson draws when small, the bell curve when large.
fn poisson(rng: &mut Rng, mean: f64) -> f64 {
    if mean < 30.0 {
        let limit = (-mean).exp();
        let (mut k, mut p) = (0.0, rng.unit());
        while p > limit && k < 500.0 {
            k += 1.0;
            p *= rng.unit();
        }
        k
    } else {
        (mean + mean.sqrt() * rng.normal()).round().max(0.0)
    }
}

/// The simulated experiment.
pub struct Table {
    /// Per gene, the counts of the control samples then the treated ones.
    pub counts: Vec<Vec<f64>>,
    /// Per gene: +1 truly up, −1 truly down, 0 unchanged.
    pub truth: Vec<i8>,
    /// How deeply each sample was sequenced, relative to the others.
    pub depth: Vec<f64>,
}

fn seed_of(dna: &str) -> u64 {
    dna.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

pub fn simulate(seed: u64, genes: usize, effect: f64) -> Table {
    let mut rng = Rng::new(seed);
    let depth: Vec<f64> = (0..2 * REPS).map(|_| 0.7 + 0.7 * rng.unit()).collect();
    let base: Vec<f64> = (0..genes).map(|_| 2f64.powf(5.0 + 6.0 * rng.unit())).collect();
    let mut truth = vec![0i8; genes];
    if effect > 0.0 {
        let mut order: Vec<usize> = (0..genes).collect();
        for k in (1..genes).rev() {
            order.swap(k, rng.below(k + 1));
        }
        let changed = (genes / 4).max(2).min(genes);
        for (k, &g) in order.iter().take(changed).enumerate() {
            truth[g] = if k % 2 == 0 { 1 } else { -1 };
        }
    }
    let counts = (0..genes)
        .map(|g| {
            (0..2 * REPS)
                .map(|s| {
                    let fold = if s >= REPS { 2f64.powf(effect * truth[g] as f64) } else { 1.0 };
                    let wanted = base[g] * fold * depth[s] * gamma_mean_one(&mut rng, 1.0 / DISPERSION);
                    poisson(&mut rng, wanted)
                })
                .collect()
        })
        .collect();
    Table { counts, truth, depth }
}

/// What the analysis works out for one gene.
pub struct GeneResult {
    /// log2(counts per million + 1), per sample.
    pub logs: Vec<f64>,
    pub log2_fold: f64,
    pub t: f64,
    pub df: f64,
    pub p: f64,
    pub adjusted: f64,
    pub called: bool,
}

pub fn analyse(counts: &[Vec<f64>]) -> (Vec<f64>, Vec<GeneResult>) {
    let samples = counts.first().map_or(0, |r| r.len());
    let library: Vec<f64> = (0..samples).map(|s| counts.iter().map(|r| r[s]).sum()).collect();
    let half = samples / 2;
    let mut out: Vec<GeneResult> = counts
        .iter()
        .map(|row| {
            let logs: Vec<f64> = row.iter().zip(&library).map(|(c, l)| (c / l.max(1.0) * 1e6 + 1.0).log2()).collect();
            let (t, df, p) = welch(&logs[..half], &logs[half..]);
            let log2_fold = mean(&logs[half..]) - mean(&logs[..half]);
            GeneResult { logs, log2_fold, t, df, p, adjusted: 1.0, called: false }
        })
        .collect();
    let adjusted = benjamini_hochberg(&out.iter().map(|g| g.p).collect::<Vec<_>>());
    for (g, a) in out.iter_mut().zip(adjusted) {
        g.adjusted = a;
        g.called = a < FDR;
    }
    (library, out)
}

// ---------------------------------------------------------------- the picture

fn ramp(t: f64, lo: [u8; 3], hi: [u8; 3]) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [0, 1, 2].map(|k| (lo[k] as f64 + (hi[k] as f64 - lo[k] as f64) * t) as u8)
}

fn name(g: usize) -> String {
    format!("gene {}", g + 1)
}

fn sample_name(s: usize) -> String {
    if s < REPS { format!("control {}", s + 1) } else { format!("treated {}", s + 1 - REPS) }
}

/// What the heat map's colours show.
#[derive(Clone, Copy, PartialEq)]
enum Heat {
    Counts,
    Logs,
    Z,
}

fn heat(table: &Table, res: &[GeneResult], what: Heat, truth: bool) -> Vec<Shape> {
    let genes = table.counts.len();
    let row = 1.5 / genes.max(1) as f32;
    let top = table.counts.iter().flatten().fold(1.0f64, |m, c| m.max(*c));
    let top_log = res.iter().flat_map(|g| &g.logs).fold(1.0f64, |m, c| m.max(*c));
    let mut out = Vec::new();
    for g in 0..genes {
        let y = 0.75 - (g as f32 + 0.5) * row;
        let m = mean(&res[g].logs);
        let sd = variance(&res[g].logs).sqrt();
        for s in 0..2 * REPS {
            let x = -0.82 + s as f32 * 0.11 + if s >= REPS { 0.04 } else { 0.0 };
            let c = table.counts[g][s];
            let (color, said) = match what {
                Heat::Counts => (ramp((c + 1.0).ln() / (top + 1.0).ln(), [36, 40, 54], [250, 200, 90]), format!("{c:.0} reads")),
                Heat::Logs => (ramp(res[g].logs[s] / top_log, [36, 40, 54], [90, 200, 120]), format!("{c:.0} reads, log2 of counts per million {:.2}", res[g].logs[s])),
                Heat::Z => {
                    let z = if sd > 1e-12 { (res[g].logs[s] - m) / sd } else { 0.0 };
                    (if z >= 0.0 { ramp(z / 1.5, [44, 46, 54], [240, 100, 90]) } else { ramp(-z / 1.5, [44, 46, 54], [80, 140, 250]) }, format!("{:+.2} spreads from this gene's own average", z))
                }
            };
            out.push(Shape::block(format!("h{g}_{s}"), x, y, 0.05, row * 0.45, color).info(format!("{}, {} (simulated): {said}.", name(g), sample_name(s))));
        }
        if truth {
            let (color, said) = match (table.truth[g] != 0, res[g].called) {
                (true, true) => ([90, 200, 120], "truly changed and called: found"),
                (true, false) => ([250, 200, 90], "truly changed but not called: missed"),
                (false, true) => ([240, 110, 110], "not changed but called: a false alarm"),
                (false, false) => ([70, 74, 86], "not changed and not called"),
            };
            out.push(Shape::block(format!("t{g}"), -0.92, y, 0.02, row * 0.45, color).z(0.02).info(format!("{}: {said}.", name(g))));
        }
    }
    out.push(Shape::text("control", -0.71, 0.85, "control").info("Three simulated samples without the treatment."));
    out.push(Shape::text("treated", -0.34, 0.85, "treated").info("Three simulated samples with the treatment."));
    out
}

/// The volcano: change to the right and left, certainty upwards.
fn volcano(table: &Table, res: &[GeneResult], with_p: bool, adjusted: bool, truth: bool) -> Vec<Shape> {
    let xm = res.iter().fold(1.0f64, |m, g| m.max(g.log2_fold.abs()));
    let ym = res.iter().fold(2.0f64, |m, g| m.max(-g.p.max(1e-300).log10()));
    let mut out = Vec::new();
    for (g, r) in res.iter().enumerate() {
        let x = 0.55 + 0.38 * (r.log2_fold / xm) as f32;
        let y = if with_p { -0.7 + 1.4 * (-r.p.max(1e-300).log10() / ym) as f32 } else { -0.7 };
        let color = if truth {
            match (table.truth[g] != 0, r.called) {
                (true, true) => [90, 200, 120],
                (true, false) => [250, 200, 90],
                (false, true) => [240, 110, 110],
                (false, false) => [110, 116, 130],
            }
        } else if adjusted && r.called {
            if r.log2_fold > 0.0 { [240, 100, 90] } else { [80, 140, 250] }
        } else {
            [150, 156, 170]
        };
        let said = if with_p { format!(", p = {:.4}{}", r.p, if adjusted { format!(", adjusted {:.4}", r.adjusted) } else { String::new() }) } else { String::new() };
        out.push(Shape::dot(format!("v{g}"), x, y, 0.016, color).z(0.02).info(format!("{}: log2 fold change {:+.2}{said}.", name(g), r.log2_fold)));
    }
    out.push(Shape::block("axis", 0.55, -0.74, 0.4, 0.004, [120, 126, 140]).info(format!("Change: from {:.1} times less on the left to {:.1} times more on the right (log2 {:+.1} to {:+.1}).", 2f64.powf(xm), 2f64.powf(xm), -xm, xm)));
    out.push(Shape::block("zero", 0.55, 0.0, 0.003, 0.72, [70, 74, 86]).info("No change: genes on this line are read as much with the treatment as without."));
    out.push(Shape::text("volcano", 0.55, 0.85, if with_p { "volcano" } else { "fold change" }).info("Each dot is a gene. Right: read more after treatment. Left: less. Higher: less likely to be chance."));
    out
}

impl Process for Expression {
    fn key(&self) -> &'static str {
        "expression"
    }
    fn name(&self) -> &'static str {
        mark("Differential expression")
    }
    fn about(&self) -> &'static str {
        mark("Reads are counted per gene in treated and untreated samples, and statistics decide which genes really changed.")
    }
    fn group(&self) -> Group {
        Group::Data
    }
    fn example(&self) -> &'static str {
        "ATGGCTAGCAAGGGCGAGGAACTGTTCACCGGCGTGGTGCCCATCCTGGTCGAGCTGGACGGCGACGTAAACGGCCAC"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let genes = params.whole(self, "genes").clamp(8, 40);
        let effect = params.number(self, "effect").clamp(0.0, 4.0);
        let table = simulate(seed_of(dna), genes, effect);
        let (library, res) = analyse(&table.counts);
        let changed = table.truth.iter().filter(|t| **t != 0).count();
        let called = res.iter().filter(|g| g.called).count();
        let raw = res.iter().filter(|g| g.p < 0.05).count();
        let found = (0..genes).filter(|&g| table.truth[g] != 0 && res[g].called).count();
        let false_alarms = called - found;
        let missed = changed - found;
        let mean_log: Vec<f64> = res.iter().map(|g| mean(&g.logs)).collect();
        let dot = |g: usize| if res[g].called { if res[g].log2_fold > 0.0 { [240, 100, 90] } else { [80, 140, 250] } } else { [150, 156, 170] };
        let ma = Chart {
            title: "Change against expression".into(),
            x: "average log2 counts per million".into(),
            y: "log2 fold change".into(),
            lines: Vec::new(),
            points: (0..genes).map(|g| (mean_log[g], res[g].log2_fold, [150, 156, 170])).collect(),
            mark: None,
        };
        let volcano_chart = |colored: bool| Chart {
            title: "Volcano".into(),
            x: "log2 fold change".into(),
            y: "−log10 p".into(),
            lines: Vec::new(),
            points: (0..genes).map(|g| (res[g].log2_fold, -res[g].p.max(1e-300).log10(), if colored { dot(g) } else { [150, 156, 170] })).collect(),
            mark: None,
        };
        let sim = "The numbers are simulated, not measured.";
        let mut steps = Vec::new();

        let lib_text: Vec<String> = library.iter().map(|l| format!("{l:.0}")).collect();
        steps.push(
            step("experiment", format!("An experiment asks which genes a treatment switches up or down: RNA is taken from 3 untreated and 3 treated samples, sequenced, and the reads that land on each gene are counted. Here that table is simulated for {genes} genes by a seeded generator with realistic noise (counts scatter like a negative binomial); your DNA only sets the seed, it is not analysed. {} were truly changed by a log2 of {effect:.1} ({:.1} times), and the analysis below does not know which.", if changed == 0 { "No genes".to_string() } else { format!("{changed} genes") }, 2f64.powf(effect)))
                .a(dna)
                .nums(vec![genes as f64, changed as f64, effect])
                .sketch(heat(&table, &res, Heat::Counts, false)),
        );
        let (lo, hi) = table.counts.iter().flatten().fold((f64::MAX, 0.0f64), |(l, h), c| (l.min(*c), h.max(*c)));
        steps.push(
            step("counts", format!("The count table: {genes} rows, one per gene, and 6 columns, one per sample; the brighter a cell, the more reads. The counts run from {lo:.0} to {hi:.0}, because some genes are simply read far more than others. {sim}"))
                .nums(vec![lo, hi])
                .sketch(heat(&table, &res, Heat::Counts, false)),
        );
        let (lmin, lmax) = library.iter().fold((f64::MAX, 0.0f64), |(l, h), c| (l.min(*c), h.max(*c)));
        steps.push(
            step("library size", format!("Before comparing, look at how many reads each sample has in all: {}. The largest has {:.2} times as many as the smallest, only because it was sequenced more deeply (simulated so). Raw counts cannot be compared across samples.", lib_text.join(", "), lmax / lmin.max(1.0)))
                .nums(library.clone())
                .sketch(heat(&table, &res, Heat::Counts, false)),
        );
        let g0 = (0..genes).fold(0, |b, g| if res[g].p < res[b].p { g } else { b });
        let cpm0 = table.counts[g0][0] / library[0].max(1.0) * 1e6;
        steps.push(
            step("normalise", format!("So each count is divided by its sample's total and multiplied by a million: counts per million. For {} in the first control sample, {:.0} reads of {:.0} become {cpm0:.0} per million. (Real pipelines use more careful scalings; this is the simplest honest one.) Then the logarithm to base 2 is taken, of the value plus 1, so that doubling is always one step, whatever the size: log2({cpm0:.0} + 1) = {:.2}.", name(g0), table.counts[g0][0], library[0], res[g0].logs[0]))
                .nums(res[g0].logs.clone())
                .sketch(heat(&table, &res, Heat::Logs, false)),
        );
        let up = res.iter().filter(|g| g.log2_fold >= 1.0).count();
        let down = res.iter().filter(|g| g.log2_fold <= -1.0).count();
        let mut sk = heat(&table, &res, Heat::Logs, false);
        sk.extend(volcano(&table, &res, false, false, false));
        steps.push(
            step("fold change", format!("The change of a gene is the average of its three treated values minus the average of its three control values: the log2 fold change. +1 means read twice as much, −1 half as much. {up} genes are at +1 or above, {down} at −1 or below. But with three samples a side, some of that is chance: a number alone is not a finding."))
                .nums(res.iter().map(|g| g.log2_fold).collect())
                .sketch(sk)
                .chart(ma),
        );
        let r0 = &res[g0];
        let (c0, t0) = (&r0.logs[..REPS], &r0.logs[REPS..]);
        let mut sk = heat(&table, &res, Heat::Logs, false);
        sk.extend(volcano(&table, &res, true, false, false));
        steps.push(
            step("t-test", format!("Is a change larger than the scatter between samples of the same kind? Welch's t-test divides the difference by its uncertainty. For {}: controls average {:.2}, treated {:.2}, difference {:+.2}; the scatter gives an uncertainty of {:.3}, so t = {:.2} with {:.1} degrees of freedom. The chance of a t this far from zero when nothing changed is p = {:.5}.", name(g0), mean(c0), mean(t0), r0.log2_fold, if r0.t.abs() > 0.0 && r0.t.is_finite() { (r0.log2_fold / r0.t).abs() } else { 0.0 }, r0.t, r0.df, r0.p))
                .at(g0)
                .nums(vec![r0.t, r0.df, r0.p])
                .sketch(sk.clone())
                .chart(volcano_chart(false)),
        );
        steps.push(
            step("p-values", format!("The same test for every gene: {raw} of {genes} have p below 0.05. That line is not safe when many genes are tested at once: with {genes} tests and nothing going on, {:.1} would pass it by chance alone. In the picture a gene is the higher the smaller its p.", genes as f64 * 0.05))
                .nums(res.iter().map(|g| g.p).collect())
                .sketch(sk)
                .chart(volcano_chart(false)),
        );
        let mut sk = heat(&table, &res, Heat::Logs, false);
        sk.extend(volcano(&table, &res, true, true, false));
        steps.push(
            step("adjust", format!("The Benjamini–Hochberg adjustment corrects for that. The p-values are ranked from smallest to largest, each is multiplied by the number of genes and divided by its rank, and none may be smaller than the one after it. The smallest, {:.5} for {}, becomes {:.5}. Calling every gene with an adjusted p below {FDR} means that about one call in twenty, on average, is expected to be false. {called} gene{} pass.", r0.p, name(g0), r0.adjusted, if called == 1 { "" } else { "s" }))
                .nums(res.iter().map(|g| g.adjusted).collect())
                .sketch(sk.clone())
                .chart(volcano_chart(true)),
        );
        steps.push(
            step("volcano", format!("The volcano plot shows both things at once: how much a gene changed (left and right) and how sure that is (up). The called genes sit in the upper corners: {} up (red), {} down (blue). Genes at the bottom changed too little for three samples to tell, however far to the side they are.", res.iter().filter(|g| g.called && g.log2_fold > 0.0).count(), res.iter().filter(|g| g.called && g.log2_fold < 0.0).count()))
                .nums(vec![called as f64])
                .sketch(sk)
                .chart(volcano_chart(true)),
        );
        let mut sk = heat(&table, &res, Heat::Z, false);
        sk.extend(volcano(&table, &res, true, true, false));
        steps.push(
            step("heat map", format!("The heat map now shows each gene against its own average: red where a sample is above it, blue where below. A changed gene shows as three cells of one colour beside three of the other; an unchanged one is a patchwork. {sim}"))
                .sketch(sk)
                .chart(volcano_chart(true)),
        );
        let mut sk = heat(&table, &res, Heat::Z, true);
        sk.extend(volcano(&table, &res, true, true, true));
        let verdict = if changed == 0 {
            format!("With the true change set to 0, no gene was changed at all, so every call is a false alarm: there {} {false_alarms}.", if false_alarms == 1 { "is" } else { "are" })
        } else {
            format!("Of the {changed} genes truly changed, {found} were found (green) and {missed} missed (gold); {false_alarms} unchanged gene{} called by mistake (red).", if false_alarms == 1 { " was" } else { "s were" })
        };
        steps.push(
            step("truth", format!("Because this table was simulated, the truth is known, which it never is in a real experiment. {verdict} Misses are the price of only three samples a side: a smaller change or noisier genes need more samples to be seen."))
                .nums(vec![found as f64, missed as f64, false_alarms as f64])
                .sketch(sk.clone())
                .chart(volcano_chart(true)),
        );
        steps.push(
            step("done", format!("From counts to calls: counts per million, log2, a t-test per gene, an adjustment for testing many genes, and {called} of {genes} genes called at an adjusted p below {FDR}. The method is the real one in its simplest form; the data were simulated from a seed, so the gene names mean nothing and nothing here is a finding about your sequence."))
                .a(dna)
                .nums(vec![called as f64, found as f64, missed as f64, false_alarms as f64])
                .sketch(sk)
                .chart(volcano_chart(true)),
        );

        let out = obj! {
            "simulated" => true,
            "genes" => genes,
            "samples_per_group" => REPS,
            "true_log2_change" => effect,
            "truly_changed" => changed,
            "called" => called,
            "found" => found,
            "missed" => missed,
            "false_alarms" => false_alarms,
            "p_below_0_05" => raw,
            "library_sizes" => Json::Array(library.iter().map(|l| Json::from(*l)).collect()),
            "table" => Json::Array((0..genes).map(|g| obj! {
                "gene" => name(g),
                "counts" => Json::Array(table.counts[g].iter().map(|c| Json::from(*c)).collect()),
                "log2_fold_change" => res[g].log2_fold,
                "t" => if res[g].t.is_finite() { Json::from(res[g].t) } else { Json::Null },
                "p" => res[g].p,
                "adjusted_p" => res[g].adjusted,
                "called" => res[g].called,
                "truly_changed" => table.truth[g] as i64,
            }).collect()),
        };
        Run { process: "expression".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_t_distribution_matches_the_printed_table() {
        // Two-sided 5% points of Student's t: 12.706 (1), 4.303 (2), 2.776 (4), 2.228 (10), 1.960 (many).
        for (t, df) in [(12.706, 1.0), (4.303, 2.0), (2.776, 4.0), (2.228, 10.0), (1.960, 1e6)] {
            assert!((t_p_value(t, df) - 0.05).abs() < 2e-4, "t {t}, df {df}: {}", t_p_value(t, df));
        }
        // 1% points: 63.657 (1), 4.604 (4).
        assert!((t_p_value(63.657, 1.0) - 0.01).abs() < 1e-5);
        assert!((t_p_value(4.604, 4.0) - 0.01).abs() < 1e-4);
        // With one degree of freedom it is the Cauchy curve: p = 1 − 2·atan(t)/π, so t = 1 gives 0.5.
        assert!((t_p_value(1.0, 1.0) - 0.5).abs() < 1e-12);
        assert!((t_p_value(0.0, 5.0) - 1.0).abs() < 1e-12);
        assert_eq!(t_p_value(-2.776, 4.0), t_p_value(2.776, 4.0));
    }

    #[test]
    fn gamma_and_beta_by_hand() {
        assert!((ln_gamma(5.0) - 24f64.ln()).abs() < 1e-12);
        assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
        // I_x(1, 1) = x, I_x(2, 1) = x², and the symmetry I_x(a, b) = 1 − I_(1−x)(b, a).
        assert!((beta_inc(1.0, 1.0, 0.3) - 0.3).abs() < 1e-12);
        assert!((beta_inc(2.0, 1.0, 0.3) - 0.09).abs() < 1e-12);
        assert!((beta_inc(2.5, 4.0, 0.7) + beta_inc(4.0, 2.5, 0.3) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn welch_by_hand() {
        // 1, 2, 3 against 4, 5, 6: means 2 and 5, both variances 1, so t = 3 / sqrt(2/3) and df = 4.
        let (t, df, p) = welch(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        assert!((t - 3.0 / (2.0f64 / 3.0).sqrt()).abs() < 1e-12);
        assert!((df - 4.0).abs() < 1e-12);
        assert!((p - 0.021312).abs() < 1e-5, "{p}");
        // Unequal spread: variances 1 and 16 give df = (1/3 + 16/3)² / ((1/9 + 256/9) / 2).
        let (_, df, _) = welch(&[1.0, 2.0, 3.0], &[0.0, 4.0, 8.0]);
        assert!((df - (17.0f64 / 3.0).powi(2) / (257.0 / 18.0)).abs() < 1e-12);
        assert_eq!(welch(&[2.0, 2.0, 2.0], &[2.0, 2.0, 2.0]).2, 1.0);
    }

    #[test]
    fn benjamini_hochberg_by_hand() {
        // 0.01·4/1, 0.02·4/2, 0.03·4/3, 0.5·4/4, each no larger than the next.
        let a = benjamini_hochberg(&[0.03, 0.01, 0.5, 0.02]);
        for (got, want) in a.iter().zip([0.04, 0.04, 0.5, 0.04]) {
            assert!((got - want).abs() < 1e-12, "{a:?}");
        }
        assert_eq!(benjamini_hochberg(&[0.9, 0.8]), vec![0.9, 0.9]);
    }

    #[test]
    fn the_simulation_holds_what_it_says() {
        let t = simulate(7, 24, 2.0);
        assert_eq!(t.counts.len(), 24);
        assert_eq!(t.truth.iter().filter(|x| **x != 0).count(), 6);
        assert!(simulate(7, 24, 0.0).truth.iter().all(|x| *x == 0));
        // The noise is right on average: gamma draws average 1, Poisson draws average their mean.
        let mut rng = Rng::new(3);
        let g: f64 = (0..20000).map(|_| gamma_mean_one(&mut rng, 20.0)).sum::<f64>() / 20000.0;
        assert!((g - 1.0).abs() < 0.01, "{g}");
        let p: f64 = (0..20000).map(|_| poisson(&mut rng, 4.0)).sum::<f64>() / 20000.0;
        assert!((p - 4.0).abs() < 0.08, "{p}");
        // A strong true change is mostly found, and in the right direction.
        let big = simulate(11, 40, 4.0);
        let (_, res) = analyse(&big.counts);
        for (g, r) in res.iter().enumerate() {
            if big.truth[g] != 0 {
                assert_eq!(r.log2_fold > 0.0, big.truth[g] > 0);
            }
        }
        let run = Expression.run("ACGT", &Params::default());
        assert!((6..=40).contains(&run.steps.len()));
        assert!(run.steps.iter().take(2).all(|s| s.note.contains("simulated")));
    }
}
