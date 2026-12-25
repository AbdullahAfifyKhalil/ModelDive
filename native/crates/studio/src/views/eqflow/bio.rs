//! What the biology view computes, as equations: the alignment table, read quality, expression
//! counts, spectra, distances in a structure, a tree's branches, a protein model's mutation scan.

use std::sync::Arc;

use modeldive_core::bio::{Structure, Tree, Variant};
use modeldive_core::bio_mzml::Spectrum;

use super::ex::{self, at, n};
use super::{Motion, Stage, Vals};
use crate::lang::{tr, trf};

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|x| *x as f32).collect()
}

/// One cell of a Needleman and Wunsch table, then the whole path. `k` counts along the path.
pub fn alignment(a: &str, b: &str, dp: &[Vec<f64>], path: &[(usize, usize)], rows: (&str, &str), score: (f64, f64, f64), k: usize) -> Vec<Stage> {
    let (ma, mi, gap) = score;
    let (ac, bc): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let cell = |i: usize, j: usize| dp.get(i).and_then(|r| r.get(j)).copied();
    // The path begins in the corner (0, 0), where nothing has been compared.
    let steps: Vec<(usize, usize)> = path.iter().copied().filter(|p| *p != (0, 0)).collect();
    let Some(&(i, j)) = steps.get(k.min(steps.len().saturating_sub(1))) else { return Vec::new() };
    let Some(here) = cell(i, j) else { return Vec::new() };
    let g = trf("Table cell, row {} column {}", &[&i, &j]);
    let mut out = Vec::new();
    if i > 0 && j > 0 {
        let (Some(d), Some(u), Some(l)) = (cell(i - 1, j - 1), cell(i - 1, j), cell(i, j - 1)) else { return out };
        let (x, y) = (ac[i - 1], bc[j - 1]);
        let s = if x == y { ma } else { mi };
        out.push(
            Stage::new("letters", &g, trf("Compare {} with {}", &[&x, &y]), tr("Equal letters earn the match score, different letters the mismatch score."), "s = \\begin{cases} m & a_i = b_j \\\\ q & a_i \\neq b_j \\end{cases}", "biology-sequences")
                .input(Vals::new("r", tr("the scores for a match, a mismatch and a gap"), f32s(&[ma, mi, gap])).names(vec!["m".into(), "q".into(), "g".into()]))
                .output(Vals::one("s", if x == y { tr("they are equal") } else { tr("they differ") }, s as f32))
                .calc(move |_, _| Some(if x == y { at("m", ma, 0, 0) } else { at("q", mi, 0, 1) })),
        );
        let ways = [d + s, u + gap, l + gap];
        let names = vec![tr("pair the two letters"), tr("gap in B"), tr("gap in A")];
        out.push(
            Stage::new("ways", &g, tr("Three ways to get here"), tr("Pair both letters, or set one letter against a gap. Each way adds its price to a cell that is already filled in."), "o = [\\, F_{i-1,j-1} + s,\\; F_{i-1,j} + g,\\; F_{i,j-1} + g \\,]", "biology-sequences")
                .motion(Motion::Merge(Arc::new(f32s(&[d, u, l])), Arc::new(f32s(&ways))))
                .input(Vals::new("F", tr("the three cells already filled in"), f32s(&[d, u, l])).names(vec![tr("diagonal"), tr("above"), tr("left")]))
                .input(Vals::new("c", tr("the price of each way"), f32s(&[s, gap, gap])))
                .output(Vals::new("o", tr("the three offers"), f32s(&ways)).names(names.clone()))
                .calc(move |w, _| Some(ex::add(vec![at(format!("F_{{{w}}}"), [d, u, l][w.min(2)], 0, w), at(format!("c_{{{w}}}"), [s, gap, gap][w.min(2)], 1, w)]))),
        );
        out.push(
            Stage::new("best", &g, tr("Keep the best one"), tr("The cell holds the best score of any alignment of the two beginnings. Filling every cell this way tries all alignments without listing them."), "F_{i,j} = \\max(o)", "biology-sequences")
                .motion(Motion::Bars { before: Arc::new(f32s(&ways)), after: Arc::new(f32s(&ways)), names: names.clone(), hot: (0..3).find(|w| ways[*w] == here) })
                .input(Vals::new("o", tr("the three offers"), f32s(&ways)).names(names).from("ways", 0))
                .output(Vals::one("F_{i,j}", tr("the score written into the table"), here as f32))
                .calc(move |_, _| Some(ex::max((0..3).map(|w| at(format!("o_{{{w}}}"), ways[w], 0, w)).collect()))),
        );
    } else {
        let len = i.max(j) as f64;
        out.push(
            Stage::new("edge", &g, tr("At the edge only gaps are possible"), tr("One sequence has not begun yet, so every letter so far stands against a gap."), if i > 0 { "F_{i,0} = i \\, g" } else { "F_{0,j} = j \\, g" }, "biology-sequences")
                .input(Vals::new("r", tr("the scores for a match, a mismatch and a gap"), f32s(&[ma, mi, gap])).names(vec!["m".into(), "q".into(), "g".into()]))
                .output(Vals::one("F", tr("the score written into the table"), here as f32))
                .calc(move |_, _| Some(ex::mul(vec![n(len), at("g", gap, 0, 2)]))),
        );
    }
    let cols: Vec<(char, char)> = rows.0.chars().zip(rows.1.chars()).collect();
    let (gaps, same) = (cols.iter().filter(|c| c.0 == '-' || c.1 == '-').count(), cols.iter().filter(|c| c.0 == c.1 && c.0 != '-').count());
    let (nm, nx, ng) = (same as f64, (cols.len() - gaps - same) as f64, gaps as f64);
    let g = tr("The finished alignment");
    let counts = || Vals::new("n", tr("columns of each kind"), f32s(&[nm, nx, ng])).names(vec![tr("equal"), tr("different"), tr("gap")]);
    let agrees = dp.last().and_then(|r| r.last()).is_some_and(|c| (c - (nm * ma + nx * mi + ng * gap)).abs() < 1e-6);
    if agrees {
        out.push(
        Stage::new("score", &g, tr("The score, added up from its columns"), tr("The corner of the table and this sum must agree, and here they do."), "S = n_m m + n_q q + n_g g", "biology-sequences")
            .motion(Motion::Terms)
            .input(counts())
            .input(Vals::new("r", tr("the scores for a match, a mismatch and a gap"), f32s(&[ma, mi, gap])).names(vec!["m".into(), "q".into(), "g".into()]))
            .output(Vals::one("S", tr("the score of the alignment"), (nm * ma + nx * mi + ng * gap) as f32))
            .calc(move |_, _| Some(ex::add((0..3).map(|w| ex::mul(vec![at(["n_m", "n_q", "n_g"][w], [nm, nx, ng][w], 0, w), at(["m", "q", "g"][w], [ma, mi, gap][w], 1, w)])).collect()))),
        );
    }
    let all = cols.len() as f64;
    if all > 0.0 {
        out.push(
            Stage::new("identity", &g, tr("How alike they are"), tr("The share of columns with the same letter in both."), "p = \\frac{n_m}{L}", "probability")
                .input(counts())
                .output(Vals::one("p", tr("identity"), (nm / all) as f32))
                .calc(move |_, _| Some(ex::div(at("n_m", nm, 0, 0), n(all)))),
        );
    }
    out
}

/// Phred: a quality score is the chance of an error on a logarithmic scale.
fn phred(g: &str, title: String, q: f64) -> Stage {
    Stage::new("phred", g, title, tr("The score counts tenths of powers of ten: 10 is one error in ten, 20 one in a hundred, 30 one in a thousand."), "e = 10^{-Q / 10}", "probability")
        .motion(Motion::Curve(|q| 10f64.powf(-q / 10.0), "10^{-Q/10}".into()))
        .input(Vals::one("Q", tr("the quality score"), q as f32))
        .output(Vals::one("e", tr("the chance that it is wrong"), 10f64.powf(-q / 10.0) as f32))
        .calc(move |_, _| Some(ex::fun("\\operatorname{pow10}", |v| 10f64.powf(v[0]), vec![ex::div(ex::sub(n(0.0), at("Q", q, 0, 0)), n(10.0))])))
}

/// Reads: the share of G and C, of repeats, and the quality at one place.
pub fn reads(q: &modeldive_core::bio::Qc, place: usize) -> Vec<Stage> {
    if q.bases == 0 {
        return Vec::new();
    }
    let g = trf("{} sequences, {} letters", &[&q.reads, &q.bases]);
    let share = |id: &str, title: String, plain: String, tex: &'static str, what: String, count: f64, all: f64| {
        Stage::new(id, &g, title, plain, &format!("p = \\frac{{{tex}}}{{N}}"), "probability")
            .input(Vals::one(tex, what, count as f32))
            .input(Vals::one("N", tr("out of"), all as f32))
            .output(Vals::one("p", tr("the share"), (count / all) as f32))
            .calc(move |_, _| Some(ex::div(at(tex, count, 0, 0), at("N", all, 1, 0))))
    };
    let (b, r) = (q.bases as f64, q.reads as f64);
    let mut out = vec![share("gc", tr("How much is G or C"), tr("In DNA, G and C hold together with three bonds, A and T with two. The share is typical of an organism, so an odd value can mean contamination."), "n_{GC}", tr("letters that are G or C"), (q.gc * b).round(), b)];
    out.push(share("repeat", tr("How many sequences are repeats"), tr("A sequence that has come up before, letter for letter. Many of them often come from copying the sample too often in the lab."), "n_d", tr("sequences seen before"), (q.dup_frac * r).round(), r));
    if let Some((word, c)) = q.top_kmers.first().filter(|w| w.0.chars().all(|c| "ACGTacgt".contains(c))) {
        // Each read end of 24 letters offers its overlapping words of 8.
        let slots: f64 = q.length_hist.iter().map(|(l, c)| ((*l).min(24).saturating_sub(7) * c) as f64).sum();
        let (c, expect) = (*c as f64, slots / 65536.0);
        out.push(
            Stage::new("word", &g, trf("Is {} there too often?", &[word]), tr("There are 65,536 words of eight letters. If all were equally common, each would come up this many times near the ends. Far more is a sign of an adapter."), "f = \\frac{c}{w / 4^8}", "biology-sequences")
                .input(Vals::one("c", tr("times it was counted"), c as f32))
                .input(Vals::one("w", tr("places where a word can start"), slots as f32))
                .output(Vals::one("f", tr("times more than by chance"), (c / expect) as f32))
                .calc(move |_, _| Some(ex::div(at("c", c, 0, 0), ex::div(at("w", slots, 1, 0), n(65536.0))))),
        );
    }
    if !q.per_base_q.is_empty() {
        let k = place.min(q.per_base_q.len() - 1);
        out.push(phred(&trf("Letter {} of the reads", &[&(k + 1)]), tr("From quality to the chance of an error"), q.per_base_q[k]));
    }
    out
}

/// A few of one cell's counts and one gene's averages, kept when an h5ad file is opened.
#[derive(Clone, Default)]
pub struct CellSample {
    pub counts: Vec<f64>,
    pub names: Vec<String>,
    pub total: f64,
    /// The gene that differs most: its name, its mean normalised value inside cluster 0 and outside.
    pub gene: Option<(String, f64, f64)>,
}

pub fn cells(s: &CellSample) -> Vec<Stage> {
    if s.total <= 0.0 || s.counts.is_empty() {
        return Vec::new();
    }
    let g = tr("The first cell");
    let (c, t) = (s.counts.clone(), s.total);
    let per: Vec<f64> = c.iter().map(|v| v / t * 1e4).collect();
    let log: Vec<f64> = per.iter().map(|v| v.ln_1p()).collect();
    let hot = super::build::largest(&f32s(&c));
    let per2 = per.clone();
    let mut out = vec![
        Stage::new("depth", &g, tr("Make cells comparable"), tr("Some cells were read more deeply than others. Dividing by the cell's total and multiplying by ten thousand puts all cells on the same footing."), "y_j = \\frac{x_j}{N} \\cdot 10^4", "normalisation")
            .motion(Motion::Bars { before: Arc::new(f32s(&c)), after: Arc::new(f32s(&per)), names: s.names.clone(), hot: Some(hot) })
            .input(Vals::new("x", tr("this cell's counts, its strongest genes"), f32s(&c)).names(s.names.clone()))
            .input(Vals::one("N", tr("all counts of this cell"), t as f32))
            .output(Vals::new("y", tr("counts per ten thousand"), f32s(&per)).names(s.names.clone()))
            .focus(hot)
            .calc(move |j, _| Some(ex::mul(vec![ex::div(at(format!("x_{{{j}}}"), *c.get(j)?, 0, j), at("N", t, 1, 0)), n(1e4)]))),
        Stage::new("log", &g, tr("Tame the large values"), tr("The logarithm turns \"times as much\" into \"more by\", so one very active gene no longer drowns the rest. Adding one keeps zero at zero."), "z_j = \\ln(1 + y_j)", "functions-graphs")
            .motion(Motion::Curve(|v| v.ln_1p(), "\\ln(1 + y)".into()))
            .input(Vals::new("y", tr("counts per ten thousand"), f32s(&per)).names(s.names.clone()).from("depth", 0))
            .output(Vals::new("z", tr("what the clusters and the map are made from"), f32s(&log)).names(s.names.clone()))
            .focus(hot)
            .calc(move |j, _| Some(ex::ln(ex::add(vec![n(1.0), at(format!("y_{{{j}}}"), *per2.get(j)?, 0, j)])))),
    ];
    if let Some((name, a, b)) = s.gene.clone() {
        out.push(
            Stage::new("fold", &tr("Cluster 0 against all other cells"), trf("How much more {}?", &[&name]), tr("Compare the averages as a ratio on a scale of twos: 1 means twice as much, minus 1 half as much. The added one keeps silent genes from dividing by zero."), "L = \\log_2 \\frac{a + 1}{b + 1}", "biology-sequences")
                .input(Vals::one("a", tr("average inside the cluster, per ten thousand"), a as f32))
                .input(Vals::one("b", tr("average in the other cells"), b as f32))
                .output(Vals::one("L", tr("the log fold change"), ((a + 1.0) / (b + 1.0)).log2() as f32))
                .calc(move |_, _| Some(ex::log2(ex::div(ex::add(vec![at("a", a, 0, 0), n(1.0)]), ex::add(vec![at("b", b, 1, 0), n(1.0)]))))),
        );
    }
    out
}

/// Aligned reads over the first reference: how deep it is covered.
pub fn coverage(name: &str, length: usize, bases: usize) -> Vec<Stage> {
    if length == 0 {
        return Vec::new();
    }
    let (b, l) = (bases as f64, length as f64);
    vec![Stage::new("covered", &trf("Reads placed on {}", &[&name]), tr("How deep the reads lie"), tr("Add the lengths of all placed reads and spread them over the reference. A depth of 30 means that every place was read about 30 times."), "C = \\frac{\\sum_r \\ell_r}{G}", "mean-variance")
        .input(Vals::one("B", tr("letters of all placed reads"), b as f32))
        .input(Vals::one("G", tr("length of the reference"), l as f32))
        .output(Vals::one("C", tr("average depth"), (b / l) as f32))
        .calc(move |_, _| Some(ex::div(at("B", b, 0, 0), at("G", l, 1, 0))))]
}

pub fn variants(v: &[Variant]) -> Vec<Stage> {
    let mut out = Vec::new();
    if let Some((x, q)) = v.iter().find_map(|x| Some((x, x.qual?))) {
        out.push(phred(&trf("The change at {} position {}", &[&x.chrom, &x.pos]), trf("{} became {}: how sure is that?", &[&x.reff, &x.alt.join(",")]), q));
    }
    // Swaps inside a pair of look-alikes (A with G, C with T) against all other single swaps.
    let single: Vec<(char, char)> = v.iter().filter(|x| x.reff.len() == 1).filter_map(|x| Some((x.reff.chars().next()?.to_ascii_uppercase(), x.alt.first().filter(|a| a.len() == 1)?.chars().next()?.to_ascii_uppercase()))).filter(|p| "ACGT".contains(p.0) && "ACGT".contains(p.1) && p.0 != p.1).collect();
    let ti = single.iter().filter(|p| matches!(p, ('A', 'G') | ('G', 'A') | ('C', 'T') | ('T', 'C'))).count() as f64;
    let tv = single.len() as f64 - ti;
    if tv > 0.0 {
        out.push(
            Stage::new("titv", &tr("All single-letter changes"), tr("Which kind of swap is commoner?"), tr("A with G and C with T are look-alikes and swap more easily. Random mistakes would give one half, since there are twice as many ways to make the other swaps. Human genomes give about two."), "r = \\frac{t_i}{t_v}", "biology-sequences")
                .input(Vals::new("t", tr("changes of each kind"), f32s(&[ti, tv])).names(vec![tr("look-alikes"), tr("others")]))
                .output(Vals::one("r", tr("the ratio"), (ti / tv) as f32))
                .calc(move |_, _| Some(ex::div(at("t_i", ti, 0, 0), at("t_v", tv, 0, 1)))),
        );
    }
    out
}

pub fn spectrum(s: &Spectrum) -> Vec<Stage> {
    let total: f64 = s.intensity.iter().sum();
    if s.mz.is_empty() || s.mz.len() != s.intensity.len() || total <= 0.0 {
        return Vec::new();
    }
    let g = trf("Scan {}", &[&s.id]);
    let (i1, i2, m) = (s.intensity.clone(), s.intensity.clone(), s.mz.clone());
    let top = (0..i1.len()).max_by(|a, b| i1[*a].total_cmp(&i1[*b])).unwrap_or(0);
    let peak = i1[top];
    let names: Vec<String> = s.mz.iter().map(|m| ex::num(*m)).collect();
    let rel: Vec<f64> = i1.iter().map(|v| v / peak * 100.0).collect();
    let peaks = || Vals::new("I", tr("the height of every peak"), f32s(&s.intensity)).names(names.clone());
    vec![
        Stage::new("ions", &g, tr("All ions of this scan"), tr("Add the heights of all peaks. One such sum per scan gives the curve at the top of the view."), "T = \\sum_i I_i", "numbers")
            .motion(Motion::Terms)
            .input(peaks())
            .output(Vals::one("T", tr("the total ion current"), total as f32))
            .calc(move |_, k| Some(ex::sum_top(i1.iter().copied().enumerate().collect(), k, |i| at(format!("I_{{{i}}}"), i1[i], 0, i)))),
        Stage::new("relative", &g, tr("Measured against the tallest peak"), tr("The tallest peak is set to 100, so scans of different strength can be compared."), "h_i = 100 \\, \\frac{I_i}{\\max(I)}", "normalisation")
            .input(peaks())
            .output(Vals::new("h", tr("relative height, percent"), f32s(&rel)).names(names.clone()))
            .focus(top)
            .calc(move |i, _| Some(ex::mul(vec![n(100.0), ex::div(at(format!("I_{{{i}}}"), *i2.get(i)?, 0, i), at("\\max(I)", peak, 0, top))]))),
        Stage::new("centre", &g, tr("Where the weight of the scan lies"), tr("The average mass over charge, where tall peaks count more."), "\\bar{m} = \\frac{\\sum_i m_i I_i}{T}", "mean-variance")
            .motion(Motion::Terms)
            .input(Vals::new("m", tr("mass over charge of every peak"), f32s(&s.mz)))
            .input(peaks())
            .output(Vals::one("\\bar{m}", tr("the weighted average"), (s.mz.iter().zip(&s.intensity).map(|(m, i)| m * i).sum::<f64>() / total) as f32))
            .calc({
                let i3 = s.intensity.clone();
                move |_, k| Some(ex::div(ex::sum_top((0..m.len()).map(|i| (i, m[i] * i3[i])).collect(), k, |i| ex::mul(vec![at(format!("m_{{{i}}}"), m[i], 0, i), at(format!("I_{{{i}}}"), i3[i], 1, i)])), n(total)))
            }),
    ]
}

/// A structure: the distance between two residues, whether they touch, and how compact it is.
pub fn structure(s: &Structure, pick: usize) -> Vec<Stage> {
    let ca = s.ca();
    if ca.len() < 6 {
        return Vec::new();
    }
    let i = pick.min(ca.len() - 1);
    // The nearest residue that is not a neighbour in the chain: the interesting contact.
    let dist = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
    let Some(j) = (0..ca.len()).filter(|j| j.abs_diff(i) >= 4).min_by(|a, b| dist(ca[i].3, ca[*a].3).total_cmp(&dist(ca[i].3, ca[*b].3))) else { return Vec::new() };
    let (a, b) = (ca[i].3, ca[j].3);
    let d = dist(a, b);
    let label = |k: usize| format!("{} {}", ca[k].2, ca[k].1);
    let axes = || ["x", "y", "z"].map(String::from).to_vec();
    let g = trf("{} and the residue closest to it", &[&label(i)]);
    let mean = [0, 1, 2].map(|k| ca.iter().map(|c| c.3[k]).sum::<f64>() / ca.len() as f64);
    let r2: Vec<f64> = ca.iter().map(|c| dist(c.3, mean).powi(2)).collect();
    let rg = (r2.iter().sum::<f64>() / r2.len() as f64).sqrt();
    let (off, count, far) = (r2.clone(), r2.len() as f64, super::build::largest(&f32s(&r2)));
    let first = ca[far].3;
    let all = tr("The whole chain");
    vec![
        Stage::new("distance", &g, trf("From {} to {}", &[&label(i), &label(j)]), tr("Subtract the positions along each axis, square, add, take the root. One ångström is a ten-billionth of a metre."), "d = \\sqrt{\\sum_k (a_k - b_k)^2}", "distance-similarity")
            .input(Vals::new("a", label(i), f32s(&a)).names(axes()))
            .input(Vals::new("b", label(j), f32s(&b)).names(axes()))
            .output(Vals::one("d", tr("the distance in ångström"), d as f32))
            .calc(move |_, _| Some(ex::sqrt(ex::add((0..3).map(|k| ex::sq(ex::sub(at(format!("a_{}", ["x", "y", "z"][k]), a[k], 0, k), at(format!("b_{}", ["x", "y", "z"][k]), b[k], 1, k)))).collect())))),
        Stage::new("contact", &g, if d < 8.0 { tr("They touch") } else { tr("They do not touch") }, tr("Two residues at least four places apart count as a contact when they are less than 8 ångström from each other. The dots of the contact map are these ones."), "c = [\\, d < 8 \\,]", "biology-sequences")
            .input(Vals::one("d", tr("the distance in ångström"), d as f32).from("distance", 0))
            .output(Vals::one("c", tr("1 for a contact, 0 for none"), (d < 8.0) as u8 as f32))
            .calc(move |_, _| Some(ex::fun("\\operatorname{less}", |v| (v[0] < v[1]) as u8 as f64, vec![at("d", d, 0, 0), n(8.0)]))),
        Stage::new("middle", &all, tr("How far from the middle"), trf("The middle is the average position of all residues. {} lies furthest out.", &[&label(far)]), "q_i = \\sum_k (x_{i,k} - \\bar{x}_k)^2", "mean-variance")
            .input(Vals::new("x", label(far), f32s(&first)).names(axes()))
            .input(Vals::new("\\bar{x}", tr("the middle"), f32s(&mean)).names(axes()))
            .output(Vals::one("q", tr("its squared distance from the middle"), r2[far] as f32))
            .calc(move |_, _| Some(ex::add((0..3).map(|k| ex::sq(ex::sub(at(format!("x_{}", ["x", "y", "z"][k]), first[k], 0, k), at(format!("m_{}", ["x", "y", "z"][k]), mean[k], 1, k)))).collect()))),
        Stage::new("compact", &all, tr("How compact the protein is"), tr("The root of the average squared distance: the radius of gyration. A tightly folded protein has a small one for its length."), "R_g = \\sqrt{\\frac{1}{n} \\sum_i q_i}", "mean-variance")
            .motion(Motion::Terms)
            .input(Vals::new("q", tr("every residue's squared distance from the middle"), f32s(&r2)))
            .output(Vals::one("R_g", tr("the radius of gyration, in ångström"), rg as f32))
            .calc(move |_, k| Some(ex::sqrt(ex::div(ex::sum_top(off.iter().copied().enumerate().collect(), k, |i| at(format!("q_{{{i}}}"), off[i], 0, i)), n(count))))),
    ]
}

/// The way from the root to the furthest leaf.
pub fn tree(t: &Tree) -> Vec<Stage> {
    let way = |mut i: usize| {
        let mut v = Vec::new();
        while let Some(p) = t.nodes[i].2 {
            v.push(i);
            if v.len() > t.nodes.len() {
                break;
            }
            i = p;
        }
        v.reverse();
        v
    };
    let long = |v: &[usize]| v.iter().map(|&i| t.nodes[i].1).sum::<f64>();
    let leaves: Vec<usize> = (0..t.nodes.len()).filter(|&i| t.children(i).is_empty()).collect();
    let Some(&leaf) = leaves.iter().max_by(|a, b| long(&way(**a)).total_cmp(&long(&way(**b)))) else { return Vec::new() };
    let w = way(leaf);
    if w.is_empty() {
        return Vec::new();
    }
    let l: Vec<f64> = w.iter().map(|&i| t.nodes[i].1).collect();
    let total: f64 = l.iter().sum();
    let names = w.iter().map(|&i| if t.nodes[i].0.is_empty() { tr("fork") } else { t.nodes[i].0.clone() }).collect();
    vec![Stage::new("branches", &tr("The furthest leaf"), trf("From the root to {}", &[&t.nodes[leaf].0]), tr("Every branch has a length: the change that built up along it. Add them on the way out to learn how far this leaf has moved from the root."), "d = \\sum_i b_i", "graphs")
        .motion(Motion::Terms)
        .input(Vals::new("b", tr("the branches on the way"), f32s(&l)).names(names))
        .output(Vals::one("d", tr("how far it is from the root"), total as f32))
        .calc(move |_, k| Some(ex::sum_top(l.iter().copied().enumerate().collect(), k, |i| at(format!("b_{{{i}}}"), l[i], 0, i))))]
}

/// The mutation scan of a protein model: a row of log odds, one per amino acid.
pub fn mutations(seq: &str, scan: &[Vec<f32>], contacts: &[Vec<f32>], place: usize) -> Vec<Stage> {
    let place = place.min(scan.len().saturating_sub(1));
    let Some(row) = scan.get(place).filter(|r| r.len() == 20) else { return Vec::new() };
    let amino: Vec<String> = modeldive_engine::bio_esm::AMINO.chars().map(String::from).collect();
    let was = seq.chars().nth(place).map(|c| c.to_ascii_uppercase().to_string()).unwrap_or_default();
    let odds: Vec<f64> = row.iter().map(|v| (*v as f64).exp()).collect();
    let r: Vec<f64> = row.iter().map(|v| *v as f64).collect();
    // The letter that is there has zero log odds against itself: name the best of the others.
    let best = (0..20).filter(|a| amino[*a] != was).max_by(|a, b| r[*a].total_cmp(&r[*b])).unwrap_or(0);
    let g = trf("Place {}: {}", &[&(place + 1), &was]);
    let mut out = vec![Stage::new("mutation", &g, trf("What if {} became {}?", &[&was, &amino[best]]), tr("The place is hidden and the model says how likely each amino acid is. The map holds the difference of the logarithms, and the exponential turns it back into \"times as likely\". Below one, the model finds the change worse."), "o_a = \\frac{p_a}{p_{w}} = e^{\\Delta_a}", "conditional-bayes")
        .motion(Motion::Bars { before: Arc::new(row.clone()), after: Arc::new(f32s(&odds)), names: amino.clone(), hot: Some(best) })
        .input(Vals::new("\\Delta", tr("log odds against the letter that is there"), row.clone()).names(amino.clone()))
        .output(Vals::new("o", tr("times as likely as the letter that is there"), f32s(&odds)).names(amino))
        .focus(best)
        .calc(move |a, _| Some(ex::exp(at(format!("\\Delta_{{{a}}}"), *r.get(a)?, 0, a))))];
    if let Some(c) = contacts.get(place).filter(|c| c.len() > 4) {
        let j = (0..c.len()).filter(|j| j.abs_diff(place) >= 4).max_by(|a, b| c[*a].total_cmp(&c[*b]));
        if let Some((j, p)) = j.map(|j| (j, c[j] as f64)).filter(|x| x.1 > 0.0 && x.1 < 1.0) {
            let z = (p / (1.0 - p)).ln();
            out.push(
                Stage::new("touch", &g, trf("Does it touch place {}?", &[&(j + 1)]), tr("The model weighs its attention into one number, and this curve squeezes the number between 0 and 1. The number is worked back from the chance shown in the map."), "p = \\frac{1}{1 + e^{-z}}", "activation")
                    .motion(Motion::Curve(|z| 1.0 / (1.0 + (-z).exp()), "\\frac{1}{1 + e^{-z}}".into()))
                    .input(Vals::one("z", tr("the weighed attention"), z as f32))
                    .output(Vals::one("p", tr("the chance of a contact"), p as f32))
                    .calc(move |_, _| Some(ex::div(n(1.0), ex::add(vec![n(1.0), ex::exp(ex::sub(n(0.0), at("z", z, 0, 0)))])))),
            );
        }
    }
    out
}
