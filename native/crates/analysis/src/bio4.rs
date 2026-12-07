//! Structural & protein bioinformatics algorithms (DeepMind AlphaFold DB & protein structure
//! analysis): pLDDT confidence & IDR profiling, Leiden graph PAE rigid domain segmentation
//! (contiguous & discontinuous domains), TM-score + independent-cutoff CASP GDT-TS iterative
//! structural superposition (Zhang & Skolnick 2004; Zemla 2003), superposition-free lDDT (Mariani
//! et al. 2013), DSSP backbone secondary structure (`H`/`G`/`I`/`E`/`B`/`T`/`C`) & Ramachandran
//! dihedrals (Kabsch & Sander 1983), Relative Contact Order & radius of gyration (Plaxco et al.
//! 1998), a local-frame 3Di-inspired 20-state geometric structural alphabet + matrix alignment,
//! and protein physicochemistry (Kyte–Doolittle hydropathy, Bjellqvist/ExPASy terminal-pKa
//! isoelectric point, molecular weight, extinction coefficient).

use crate::algo::{e, Entry, Frame, Input, Kind, Mat, Res, Shape, Tracer};
use crate::bio::{kabsch, nw};
use crate::bio3::{leiden, WGraph};
use modeldive_core::bio::{self, BackboneRes, Structure};
use modeldive_core::{obj, Json};

// ---------------------------------------------------------------- AlphaFold pLDDT & Disorder

/// Structural confidence summary computed from per-residue AlphaFold pLDDT scores (0–100).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PlddtReport {
    pub n: usize,
    pub mean: f64,
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub frac_very_high: f64,
    pub frac_confident: f64,
    pub frac_low: f64,
    pub frac_very_low: f64,
    /// Contiguous Intrinsically Disordered Regions (1-based inclusive residue ranges, pLDDT < 50, len >= 5).
    pub idr_regions: Vec<(usize, usize)>,
    pub conclusion: String,
}

impl PlddtReport {
    pub fn to_json(&self) -> Json {
        obj! {
            "n" => self.n,
            "mean_plddt" => self.mean,
            "median_plddt" => self.median,
            "min_plddt" => self.min,
            "max_plddt" => self.max,
            "fraction_very_high" => self.frac_very_high,
            "fraction_confident" => self.frac_confident,
            "fraction_low" => self.frac_low,
            "fraction_very_low" => self.frac_very_low,
            "idr_regions" => Json::Array(self.idr_regions.iter().map(|&(a, b)| Json::Array(vec![a.into(), b.into()])).collect()),
            "conclusion" => self.conclusion.as_str(),
        }
    }
}

/// Analyse per-residue AlphaFold pLDDT scores (0–100) into confidence bands and disordered runs.
pub fn analyze_plddt(plddt: &[f64]) -> PlddtReport {
    let n = plddt.len();
    if n == 0 {
        return PlddtReport { conclusion: "No residues to analyse.".into(), ..Default::default() };
    }
    let mut sorted = plddt.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mean = plddt.iter().sum::<f64>() / n as f64;
    let median = if n % 2 == 1 { sorted[n / 2] } else { 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]) };
    let (min, max) = (sorted[0], sorted[n - 1]);

    let (mut vh, mut cf, mut lo, mut vl) = (0usize, 0usize, 0usize, 0usize);
    for &v in plddt {
        if v >= 90.0 {
            vh += 1;
        } else if v >= 70.0 {
            cf += 1;
        } else if v >= 50.0 {
            lo += 1;
        } else {
            vl += 1;
        }
    }
    let nf = n as f64;
    let (frac_very_high, frac_confident, frac_low, frac_very_low) = (vh as f64 / nf, cf as f64 / nf, lo as f64 / nf, vl as f64 / nf);

    // Contiguous intrinsically disordered runs (pLDDT < 50, length >= 5).
    let mut idr_regions = Vec::new();
    let mut i = 0;
    while i < n {
        if plddt[i] < 50.0 {
            let st = i;
            while i < n && plddt[i] < 50.0 {
                i += 1;
            }
            if i - st >= 5 {
                idr_regions.push((st + 1, i));
            }
        } else {
            i += 1;
        }
    }

    let conclusion = if frac_very_low >= 0.45 || mean < 55.0 {
        "Predominantly intrinsically disordered (high fraction < 50 pLDDT); restrict downstream docking or structural search to ordered domains only."
    } else if frac_very_high + frac_confident >= 0.80 && mean >= 80.0 {
        "High-confidence well-folded structure across the majority of residues."
    } else if !idr_regions.is_empty() {
        "Mixed fold: confident structured core(s) flanked or connected by intrinsically disordered region(s)."
    } else {
        "Moderate-confidence fold with flexible loops or regions of uncertain local geometry."
    }
    .to_string();

    PlddtReport { n, mean, median, min, max, frac_very_high, frac_confident, frac_low, frac_very_low, idr_regions, conclusion }
}

/// Traced pLDDT confidence & disorder profiler.
pub fn plddt_profile(plddt: &[f64], win: usize, t: &mut Tracer) -> PlddtReport {
    let rep = analyze_plddt(plddt);
    let w = win.max(1);
    let mut smooth = Vec::with_capacity(plddt.len());
    for i in 0..plddt.len() {
        let a = i.saturating_sub(w / 2);
        let b = (i + w / 2 + 1).min(plddt.len());
        t.op((b - a) as u64);
        smooth.push(plddt[a..b].iter().sum::<f64>() / (b - a) as f64);
    }
    let xy: Vec<[f64; 2]> = smooth.iter().enumerate().map(|(i, &y)| [(i + 1) as f64, y]).collect();
    let marks: Vec<[f64; 2]> = rep
        .idr_regions
        .iter()
        .filter_map(|&(a, _)| smooth.get(a.saturating_sub(1)).map(|&y| [a as f64, y]))
        .collect();
    t.step(
        format!("mean pLDDT {:.1} · ≥90 {:.0}% · <50 {:.0}% · {} IDR(s)", rep.mean, rep.frac_very_high * 100.0, rep.frac_very_low * 100.0, rep.idr_regions.len()),
        Frame::Series { xy, marks },
    );
    rep
}

// ---------------------------------------------------------------- AlphaFold PAE Domain Segmentation

#[derive(Clone, Debug, PartialEq)]
pub struct PaeDomain {
    /// 1-based inclusive residue span start and end.
    pub start: usize,
    pub end: usize,
    /// 1-based inclusive contiguous segments making up this domain (multiple entries for discontinuous domains).
    pub segments: Vec<(usize, usize)>,
    pub mean_intra_pae: f64,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct PaeReport {
    pub n: usize,
    pub mean_pae: f64,
    pub min_pae: f64,
    pub max_pae: f64,
    pub confident_pair_pct: f64,
    pub sub_domains: Vec<(usize, usize)>,
    pub domains: Vec<PaeDomain>,
    /// Domain index (0-based) for each 0-based residue, or None for linker/disordered residues.
    pub residue_domain: Vec<Option<usize>>,
    /// (domain_a, domain_b, mean_inter_pae) for each pair of distinct domains.
    pub inter_domain_pae: Vec<(usize, usize, f64)>,
}

impl PaeReport {
    pub fn to_json(&self) -> Json {
        obj! {
            "n" => self.n,
            "mean_pae" => self.mean_pae,
            "min_pae" => self.min_pae,
            "max_pae" => self.max_pae,
            "confident_pair_pct" => self.confident_pair_pct,
            "sub_domains" => Json::Array(self.sub_domains.iter().map(|&(a, b)| Json::Array(vec![a.into(), b.into()])).collect()),
            "domains" => Json::Array(self.domains.iter().map(|d| {
                let len: usize = d.segments.iter().map(|&(a, b)| b.saturating_sub(a) + 1).sum();
                obj! {
                    "start" => d.start,
                    "end" => d.end,
                    "segments" => Json::Array(d.segments.iter().map(|&(a, b)| Json::Array(vec![a.into(), b.into()])).collect()),
                    "length" => len,
                    "mean_intra_pae" => d.mean_intra_pae,
                }
            }).collect()),
            "inter_domain_pae" => Json::Array(self.inter_domain_pae.iter().map(|&(a, b, p)| obj! { "a" => a + 1, "b" => b + 1, "mean_pae" => p }).collect()),
        }
    }
}

/// Segment an N×N AlphaFold PAE matrix into rigid structural domains (including discontinuous/inserted
/// domains) using Leiden graph community detection.
pub fn analyze_pae(pae: &[Vec<f64>]) -> PaeReport {
    analyze_pae_traced(pae, 7.0, 15.0, &mut Tracer::quiet())
}

fn contiguous_segments(sorted_zero_based: &[usize]) -> Vec<(usize, usize)> {
    let mut segs = Vec::new();
    let mut i = 0;
    while i < sorted_zero_based.len() {
        let st = sorted_zero_based[i];
        let mut en = st;
        while i + 1 < sorted_zero_based.len() && sorted_zero_based[i + 1] == en + 1 {
            i += 1;
            en = sorted_zero_based[i];
        }
        segs.push((st + 1, en + 1));
        i += 1;
    }
    segs
}

pub fn analyze_pae_traced(pae: &[Vec<f64>], sub_cutoff: f64, merge_cutoff: f64, t: &mut Tracer) -> PaeReport {
    let n = pae.len();
    if n == 0 || pae.iter().any(|r| r.len() != n) {
        return PaeReport::default();
    }
    let (mut sum, mut min_v, mut max_v, mut conf) = (0.0f64, f64::INFINITY, f64::NEG_INFINITY, 0usize);
    for row in pae {
        for &v in row {
            sum += v;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            if v < 5.0 {
                conf += 1;
            }
        }
    }
    let total = (n * n) as f64;
    let mean_pae = sum / total;
    let confident_pair_pct = conf as f64 / total * 100.0;

    // Adapt minimum domain size for short synthetic test matrices while using AlphaFold standard (40 / 50) for full proteins.
    let (min_sub, min_global) = if n >= 100 { (40, 50) } else { ((n / 5).max(6), (n / 4).max(8)) };

    // Build weighted undirected residue affinity graph (edge when symmetric PAE < sub_cutoff).
    // For large proteins (n > 256), combine a local window with strided long-range contacts so
    // discontinuous domains stay densely linked in O(n) edges.
    let mut adj: WGraph = vec![Vec::new(); n];
    let stride = if n > 256 { (n / 128).max(1) } else { 1 };
    for r in 0..n {
        for c in (r + 1)..n {
            if stride > 1 && c - r > 24 && (c % stride != 0) && (r % stride != 0) {
                continue;
            }
            let p = 0.5 * (pae[r][c] + pae[c][r]);
            t.op(1);
            if p < sub_cutoff {
                let w = 1.0 / (p.max(0.5) * p.max(0.5));
                adj[r].push((c, w));
                adj[c].push((r, w));
            }
        }
    }

    let (com, _) = leiden(&adj, 1.0, &mut Tracer::quiet());
    let n_com = com.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); n_com];
    for (r, &cid) in com.iter().enumerate() {
        groups[cid].push(r);
    }
    // Keep communities meeting min_sub and record their initial contiguous sub-domain segments.
    let mut active: Vec<Vec<usize>> = groups.into_iter().filter(|g| g.len() >= min_sub).collect();
    for g in &mut active {
        g.sort_unstable();
    }
    let mut sub_domains: Vec<(usize, usize)> = active.iter().flat_map(|g| contiguous_segments(g)).collect();
    sub_domains.sort_unstable();

    // Iteratively merge any pair of communities (adjacent or discontinuous) whose mean inter-PAE < merge_cutoff.
    let mean_inter = |a: &[usize], b: &[usize]| -> f64 {
        let step_a = (a.len() / 64).max(1);
        let step_b = (b.len() / 64).max(1);
        let (mut s, mut cnt) = (0.0, 0usize);
        for &r1 in a.iter().step_by(step_a) {
            for &r2 in b.iter().step_by(step_b) {
                s += pae[r1][r2] + pae[r2][r1];
                cnt += 2;
            }
        }
        if cnt > 0 { s / cnt as f64 } else { f64::INFINITY }
    };
    loop {
        let mut best: Option<(usize, usize, f64)> = None;
        for a in 0..active.len() {
            for b in (a + 1)..active.len() {
                let p = mean_inter(&active[a], &active[b]);
                t.op(1);
                if p < merge_cutoff && best.is_none_or(|(_, _, bp)| p < bp) {
                    best = Some((a, b, p));
                }
            }
        }
        let Some((a, b, _)) = best else { break };
        let other = active.remove(b);
        active[a].extend(other);
        active[a].sort_unstable();
    }

    // Filter to domains meeting min_global and order by first residue.
    active.retain(|g| g.len() >= min_global);
    active.sort_by_key(|g| g[0]);

    let mut domains = Vec::with_capacity(active.len());
    let mut residue_domain = vec![None; n];
    for (did, members) in active.iter().enumerate() {
        let (mut s, mut cnt) = (0.0, 0usize);
        for &r1 in members {
            residue_domain[r1] = Some(did);
            for &r2 in members {
                s += pae[r1][r2];
                cnt += 1;
            }
        }
        let segments = contiguous_segments(members);
        let start = segments[0].0;
        let end = segments.last().unwrap().1;
        domains.push(PaeDomain { start, end, segments, mean_intra_pae: s / cnt.max(1) as f64 });
    }

    let mut inter_domain_pae = Vec::new();
    for a in 0..active.len() {
        for b in (a + 1)..active.len() {
            let (mut s, mut cnt) = (0.0, 0usize);
            for &r1 in &active[a] {
                for &r2 in &active[b] {
                    s += pae[r1][r2] + pae[r2][r1];
                    cnt += 2;
                }
            }
            inter_domain_pae.push((a, b, s / cnt.max(1) as f64));
        }
    }

    // Emit a compact matrix frame (downsampled to <= 48×48) for algorithm replay.
    let side = n.min(48);
    let mut m = Mat::new(side, side);
    let mut hi = Vec::new();
    for r in 0..side {
        let ir = r * n / side;
        for c in 0..side {
            let ic = c * n / side;
            m.set(r, c, pae[ir][ic]);
        }
    }
    for d in &domains {
        for &(st, en) in &d.segments {
            let a = (st - 1) * side / n;
            let b = (en - 1) * side / n;
            hi.push((a, a));
            hi.push((b, b));
        }
    }
    t.step(format!("PAE mean {:.2} Å · {} rigid domain(s)", mean_pae, domains.len()), Frame::Matrix { m, hi });

    PaeReport { n, mean_pae, min_pae: min_v, max_pae: max_v, confident_pair_pct, sub_domains, domains, residue_domain, inter_domain_pae }
}

// ---------------------------------------------------------------- TM-score, GDT-TS & lDDT

/// Result of comparing two 3-D protein coordinate sets (predicted vs experimental).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct StructCompare {
    pub n_aligned: usize,
    pub rmsd: f64,
    pub tm_score: f64,
    pub gdt_ts: f64,
    pub lddt: f64,
    pub per_residue_lddt: Vec<f64>,
    pub per_residue_dist: Vec<f64>,
}

impl StructCompare {
    pub fn to_json(&self) -> Json {
        obj! {
            "n_aligned" => self.n_aligned,
            "rmsd" => self.rmsd,
            "tm_score" => self.tm_score,
            "gdt_ts" => self.gdt_ts,
            "lddt" => self.lddt,
        }
    }
}

fn apply_rt(r: &[[f64; 3]; 3], tr: [f64; 3], p: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + tr[0],
        r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + tr[1],
        r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + tr[2],
    ]
}

/// Length-normalized TM-score scale factor $d_0(L) = 1.24 \sqrt[3]{L - 15} - 1.8$, clamped $\ge 0.5$ Å.
pub fn tm_d0(len: usize) -> f64 {
    if len <= 21 {
        0.5
    } else {
        (1.24 * ((len - 15) as f64).cbrt() - 1.8).max(0.5)
    }
}

/// Superposition-free lDDT (Local Distance Difference Test, Mariani et al. 2013) on C-alpha coordinates.
pub fn lddt_coords(model: &[[f64; 3]], reference: &[[f64; 3]], radius: f64, t: &mut Tracer) -> (f64, Vec<f64>) {
    let n = model.len().min(reference.len());
    if n < 2 {
        return (1.0, vec![1.0; n]);
    }
    let thresholds = [0.5, 1.0, 2.0, 4.0];
    let mut per_res = vec![0.0; n];
    let (mut total_hits, mut total_pairs) = (0.0f64, 0usize);
    for i in 0..n {
        let (mut rhits, mut rpairs) = (0.0f64, 0usize);
        for j in 0..n {
            if i == j {
                continue;
            }
            let d_ref = bio::dist(reference[i], reference[j]);
            if d_ref <= radius {
                let d_mod = bio::dist(model[i], model[j]);
                let diff = (d_mod - d_ref).abs();
                let preserved = thresholds.iter().filter(|&&th| diff < th).count() as f64 / 4.0;
                rhits += preserved;
                rpairs += 1;
                t.op(1);
            }
        }
        per_res[i] = if rpairs > 0 { rhits / rpairs as f64 } else { 1.0 };
        total_hits += rhits;
        total_pairs += rpairs;
    }
    let global = if total_pairs > 0 { total_hits / total_pairs as f64 } else { 1.0 };
    let xy: Vec<[f64; 2]> = per_res.iter().enumerate().map(|(i, &y)| [(i + 1) as f64, y]).collect();
    t.step(format!("lDDT (R0={radius:.0} Å) = {:.4}", global), Frame::Series { xy, marks: vec![] });
    (global, per_res)
}

/// Iterative Kabsch superposition maximizing TM-score (Zhang & Skolnick 2004), independent-cutoff
/// CASP GDT-TS (Zemla 2003, 1/2/4/8 Å), and lDDT, normalized by `reference.len()`.
pub fn tm_align_coords(model: &[[f64; 3]], reference: &[[f64; 3]], t: &mut Tracer) -> StructCompare {
    tm_align_coords_norm(model, reference, reference.len(), t)
}

/// Like [`tm_align_coords`] with an explicit full target length `l_target` for TM-score / GDT-TS
/// length normalization (preventing fragment-length inflation when aligning subsets of a chain).
pub fn tm_align_coords_norm(model: &[[f64; 3]], reference: &[[f64; 3]], l_target: usize, t: &mut Tracer) -> StructCompare {
    let n = model.len().min(reference.len());
    if n == 0 {
        return StructCompare::default();
    }
    let l_norm = l_target.max(n);
    let d0 = tm_d0(l_norm);
    let d0_sq = d0 * d0;
    let dists_rt = |r: &[[f64; 3]; 3], tr: [f64; 3]| -> Vec<f64> {
        let mut ds = Vec::with_capacity(n);
        for i in 0..n {
            ds.push(bio::dist(apply_rt(r, tr, model[i]), reference[i]));
        }
        ds
    };
    let score_rt = |r: &[[f64; 3]; 3], tr: [f64; 3]| -> (f64, Vec<f64>) {
        let ds = dists_rt(r, tr);
        let tm: f64 = ds.iter().map(|&d| 1.0 / (1.0 + (d * d) / d0_sq)).sum();
        (tm / l_norm as f64, ds)
    };

    let (r0, tr0, full_rmsd) = kabsch(&model[..n], &reference[..n], &mut Tracer::quiet());
    let (mut best_tm, mut best_ds) = score_rt(&r0, tr0);
    let (mut best_r, mut best_tr) = (r0, tr0);

    // Multi-fragment seed search (L, L/2, L/4) with iterative distance-cutoff refinement (Zhang & Skolnick 2004).
    let mut seeds: Vec<(usize, usize)> = vec![(0, n)];
    for div in [2usize, 4] {
        let len = (n / div).max(4).min(n);
        let step = (len / 2).max(1);
        let mut st = 0;
        while st + len <= n {
            seeds.push((st, st + len));
            st += step;
        }
    }
    let mut seed_rts: Vec<([[f64; 3]; 3], [f64; 3])> = Vec::with_capacity(seeds.len() + 1);
    for &(st, en) in &seeds {
        let (mut r, mut tr, _) = kabsch(&model[st..en], &reference[st..en], &mut Tracer::quiet());
        seed_rts.push((r, tr));
        for iter in 0..6 {
            let (tm, ds) = score_rt(&r, tr);
            if tm > best_tm {
                best_tm = tm;
                best_ds = ds.clone();
                best_r = r;
                best_tr = tr;
            }
            let cut = (d0 + if iter == 0 { 1.5 } else { 0.5 }).max(1.5);
            let mut sub_m = Vec::new();
            let mut sub_r = Vec::new();
            for i in 0..n {
                if ds[i] <= cut {
                    sub_m.push(model[i]);
                    sub_r.push(reference[i]);
                }
            }
            if sub_m.len() < 3 {
                break;
            }
            t.op(sub_m.len() as u64);
            let (nr, ntr, _) = kabsch(&sub_m, &sub_r, &mut Tracer::quiet());
            r = nr;
            tr = ntr;
        }
    }
    seed_rts.push((best_r, best_tr));

    // True CASP GDT-TS (Zemla 2003): independent optimal rigid superposition for each cutoff 1, 2, 4, 8 Å.
    let mut gdt_sum = 0.0;
    for cut in [1.0f64, 2.0, 4.0, 8.0] {
        let mut best_hits = best_ds.iter().filter(|&&d| d <= cut).count();
        if best_hits < n {
            for &(r_init, tr_init) in &seed_rts {
                let (mut r, mut tr) = (r_init, tr_init);
                let mut prev_mask = Vec::new();
                for iter in 0..6 {
                    let ds = dists_rt(&r, tr);
                    let hits = ds.iter().filter(|&&d| d <= cut).count();
                    if hits > best_hits {
                        best_hits = hits;
                        if best_hits == n {
                            break;
                        }
                    }
                    let grow_cut = if iter == 0 && hits < 3 { (cut * 1.5).max(cut + 1.0) } else { cut };
                    let mut mask = Vec::new();
                    for (i, &d) in ds.iter().enumerate() {
                        if d <= grow_cut {
                            mask.push(i);
                        }
                    }
                    if mask.len() < 3 || mask == prev_mask {
                        break;
                    }
                    let sub_m: Vec<[f64; 3]> = mask.iter().map(|&i| model[i]).collect();
                    let sub_r: Vec<[f64; 3]> = mask.iter().map(|&i| reference[i]).collect();
                    t.op(sub_m.len() as u64);
                    let (nr, ntr, _) = kabsch(&sub_m, &sub_r, &mut Tracer::quiet());
                    r = nr;
                    tr = ntr;
                    prev_mask = mask;
                }
                if best_hits == n {
                    break;
                }
            }
        }
        gdt_sum += best_hits as f64 / l_norm as f64;
    }
    let gdt_ts = gdt_sum / 4.0;

    let (lddt, per_residue_lddt) = lddt_coords(&model[..n], &reference[..n], 15.0, &mut Tracer::quiet());
    let xy: Vec<[f64; 2]> = best_ds.iter().enumerate().map(|(i, &y)| [(i + 1) as f64, y]).collect();
    t.step(
        format!("TM-score {:.4} · GDT-TS {:.4} · RMSD {:.2} Å · lDDT {:.4}", best_tm, gdt_ts, full_rmsd, lddt),
        Frame::Series { xy, marks: vec![] },
    );
    StructCompare { n_aligned: n, rmsd: full_rmsd, tm_score: best_tm, gdt_ts, lddt, per_residue_lddt, per_residue_dist: best_ds }
}

fn aa3_to_1(res: &str) -> char {
    match res.trim().to_ascii_uppercase().as_str() {
        "ALA" => 'A', "ARG" => 'R', "ASN" => 'N', "ASP" => 'D', "CYS" => 'C',
        "GLN" => 'Q', "GLU" => 'E', "GLY" => 'G', "HIS" | "HID" | "HIE" | "HIP" => 'H',
        "ILE" => 'I', "LEU" => 'L', "LYS" => 'K', "MET" | "MSE" => 'M', "PHE" => 'F',
        "PRO" => 'P', "SER" => 'S', "THR" => 'T', "TRP" => 'W', "TYR" => 'Y', "VAL" => 'V',
        _ => 'X',
    }
}

/// Compare a predicted structure against an experimental structure on the first chain.
/// Matches by residue sequence number when numbering and identities align cleanly, and falls back
/// to Needleman–Wunsch sequence alignment before pairing coordinates; TM-score and GDT-TS are
/// normalized by the full experimental chain length `L_target`.
pub fn compare_structures(pred: &Structure, exp: &Structure) -> StructCompare {
    let ca_p = pred.ca();
    let ca_e = exp.ca();
    if ca_p.is_empty() || ca_e.is_empty() {
        return StructCompare::default();
    }
    let ch_p = ca_p[0].0;
    let ch_e = ca_e[0].0;
    let p_chain: Vec<(i32, char, [f64; 3])> = ca_p.iter().filter(|x| x.0 == ch_p).map(|x| (x.1, aa3_to_1(x.2), x.3)).collect();
    let e_chain: Vec<(i32, char, [f64; 3])> = ca_e.iter().filter(|x| x.0 == ch_e).map(|x| (x.1, aa3_to_1(x.2), x.3)).collect();
    let l_target = e_chain.len();

    // First try matching by residue sequence number when numbering and identities agree cleanly.
    use std::collections::HashMap;
    let e_map: HashMap<i32, (char, [f64; 3])> = e_chain.iter().map(|&(seq, aa, xyz)| (seq, (aa, xyz))).collect();
    let (mut pm, mut er) = (Vec::new(), Vec::new());
    let (mut ident, mut known) = (0usize, 0usize);
    for &(seq, aa_p, xyz) in &p_chain {
        if let Some(&(aa_e, ex)) = e_map.get(&seq) {
            pm.push(xyz);
            er.push(ex);
            if aa_p != 'X' && aa_e != 'X' {
                known += 1;
                if aa_p == aa_e {
                    ident += 1;
                }
            }
        }
    }
    let min_len = p_chain.len().min(e_chain.len());
    let num_match_clean = pm.len() >= 4 && pm.len() * 2 >= min_len && (known == 0 || ident * 2 >= known);
    if !num_match_clean {
        // Align sequences with Needleman–Wunsch so numbering offsets, missing loops, or tags pair correctly.
        let seq_p: String = p_chain.iter().map(|x| x.1).collect();
        let seq_e: String = e_chain.iter().map(|x| x.1).collect();
        let band = if p_chain.len().max(e_chain.len()) > 600 { Some(128) } else { None };
        let aln = nw(&seq_p, &seq_e, 2.0, -1.0, -2.0, band, &mut Tracer::quiet());
        pm.clear();
        er.clear();
        let (mut pi, mut ei) = (0usize, 0usize);
        for (ca, cb) in aln.a.chars().zip(aln.b.chars()) {
            match (ca != '-', cb != '-') {
                (true, true) => {
                    if pi < p_chain.len() && ei < e_chain.len() {
                        pm.push(p_chain[pi].2);
                        er.push(e_chain[ei].2);
                    }
                    pi += 1;
                    ei += 1;
                }
                (true, false) => pi += 1,
                (false, true) => ei += 1,
                (false, false) => {}
            }
        }
        if pm.len() < 3 {
            let n = min_len;
            pm = p_chain[..n].iter().map(|x| x.2).collect();
            er = e_chain[..n].iter().map(|x| x.2).collect();
        }
    }
    tm_align_coords_norm(&pm, &er, l_target, &mut Tracer::quiet())
}

// ---------------------------------------------------------------- DSSP & Ramachandran Dihedrals

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Signed dihedral angle (degrees in `[-180, 180]`) defined by 4 points `p0-p1-p2-p3`.
pub fn dihedral_deg(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> f64 {
    let b0 = sub3(p0, p1);
    let b1 = sub3(p2, p1);
    let b2 = sub3(p3, p2);
    let b1n = norm3(b1);
    if b1n < 1e-9 {
        return 0.0;
    }
    let u1 = [b1[0] / b1n, b1[1] / b1n, b1[2] / b1n];
    let v = [b0[0] - dot3(b0, u1) * u1[0], b0[1] - dot3(b0, u1) * u1[1], b0[2] - dot3(b0, u1) * u1[2]];
    let w = [b2[0] - dot3(b2, u1) * u1[0], b2[1] - dot3(b2, u1) * u1[1], b2[2] - dot3(b2, u1) * u1[2]];
    let x = dot3(v, w);
    let y = dot3(cross3(u1, v), w);
    y.atan2(x).to_degrees()
}

/// DSSP backbone secondary structure (`H`, `G`, `I`, `E`, `B`, `T`, `C`) and Ramachandran $(\phi, \psi)$ angles.
pub fn dssp_backbone(res: &[BackboneRes], t: &mut Tracer) -> (Vec<char>, Vec<(Option<f64>, Option<f64>)>) {
    let n = res.len();
    let mut ss = vec!['C'; n];
    let mut rama = vec![(None, None); n];
    if n == 0 {
        return (ss, rama);
    }

    let same_chain = |a: usize, b: usize| -> bool {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let ch = &res[lo].chain;
        (lo..=hi).all(|k| &res[k].chain == ch)
    };

    // 1. Compute exact Ramachandran (phi, psi) dihedrals wherever full backbone (N, CA, C) is present.
    let mut has_full_bb = false;
    for i in 0..n {
        let same_prev = i > 0 && res[i - 1].chain == res[i].chain;
        let same_next = i + 1 < n && res[i + 1].chain == res[i].chain;
        let phi = if same_prev {
            match (res[i - 1].c, res[i].n, res[i].c) {
                (Some(cm), Some(ni), Some(ci)) => {
                    has_full_bb = true;
                    Some(dihedral_deg(cm, ni, res[i].ca, ci))
                }
                _ => None,
            }
        } else {
            None
        };
        let psi = if same_next {
            match (res[i].n, res[i].c, res[i + 1].n) {
                (Some(ni), Some(ci), Some(np)) => {
                    has_full_bb = true;
                    Some(dihedral_deg(ni, res[i].ca, ci, np))
                }
                _ => None,
            }
        } else {
            None
        };
        rama[i] = (phi, psi);
    }

    // 2. Estimate amide H positions along C=O of previous residue (Kabsch & Sander 1983) and test H-bonds E < -0.5 kcal/mol.
    //    Proline (`PRO`) lacks an amide hydrogen and cannot donate a backbone H-bond.
    let mut h_pos: Vec<Option<[f64; 3]>> = vec![None; n];
    for i in 1..n {
        if res[i].res_name.trim().eq_ignore_ascii_case("PRO") {
            continue;
        }
        if res[i - 1].chain == res[i].chain {
            if let (Some(cm), Some(om), Some(ni)) = (res[i - 1].c, res[i - 1].o, res[i].n) {
                let co = sub3(cm, om);
                let l = norm3(co);
                if l > 1e-6 {
                    // N-H unit vector anti-parallel to C=O, bond length 1.01 Å.
                    h_pos[i] = Some([ni[0] + co[0] / l * 1.01, ni[1] + co[1] / l * 1.01, ni[2] + co[2] / l * 1.01]);
                }
            }
        }
    }

    let hbond = |donor: usize, acc: usize| -> f64 {
        if donor == acc || (res[donor].chain == res[acc].chain && donor.abs_diff(acc) < 2) {
            return 0.0;
        }
        let (Some(ni), Some(hi), Some(cj), Some(oj)) = (res[donor].n, h_pos[donor], res[acc].c, res[acc].o) else {
            return 0.0;
        };
        let r_on = bio::dist(oj, ni).max(0.5);
        let r_ch = bio::dist(cj, hi).max(0.5);
        let r_oh = bio::dist(oj, hi).max(0.5);
        let r_cn = bio::dist(cj, ni).max(0.5);
        0.084 * 332.0 * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn)
    };

    let mut hbond_found = false;
    if has_full_bb {
        // 4-turns -> alpha-helix (H), 3-turns -> 3_10 helix (G), 5-turns -> pi-helix (I),
        // antiparallel/parallel beta bridges -> isolated bridge (B) vs >=2-bridge ladder (E).
        let mut turn3 = vec![false; n];
        let mut turn4 = vec![false; n];
        let mut turn5 = vec![false; n];
        for i in 0..n {
            if i + 3 < n && same_chain(i, i + 3) && hbond(i + 3, i) < -0.5 {
                turn3[i] = true;
                hbond_found = true;
            }
            if i + 4 < n && same_chain(i, i + 4) && hbond(i + 4, i) < -0.5 {
                turn4[i] = true;
                hbond_found = true;
            }
            if i + 5 < n && same_chain(i, i + 5) && hbond(i + 5, i) < -0.5 {
                turn5[i] = true;
                hbond_found = true;
            }
            t.op(3);
        }
        // Alpha-helices ('H'): two consecutive 4-turns on the same chain.
        for i in 1..n.saturating_sub(4) {
            if turn4[i - 1] && turn4[i] && same_chain(i - 1, i + 4) {
                for slot in ss.iter_mut().skip(i).take(4) {
                    *slot = 'H';
                }
            }
        }
        // Collect all parallel & antiparallel beta-bridges (requiring chain continuity across i-1..=i+1 and j-1..=j+1).
        let mut bridges: Vec<(usize, usize, bool)> = Vec::new();
        for i in 1..n.saturating_sub(1) {
            let same_i = res[i - 1].chain == res[i].chain && res[i].chain == res[i + 1].chain;
            for j in i + 3..n.saturating_sub(1) {
                let same_j = res[j - 1].chain == res[j].chain && res[j].chain == res[j + 1].chain;
                let anti = (hbond(i, j) < -0.5 && hbond(j, i) < -0.5)
                    || (same_i && same_j && hbond(j + 1, i - 1) < -0.5 && hbond(i + 1, j - 1) < -0.5);
                let para = same_i
                    && same_j
                    && ((hbond(j, i - 1) < -0.5 && hbond(i + 1, j) < -0.5)
                        || (hbond(i, j - 1) < -0.5 && hbond(j + 1, i) < -0.5));
                if anti {
                    hbond_found = true;
                    bridges.push((i, j, false));
                }
                if para {
                    hbond_found = true;
                    bridges.push((i, j, true));
                }
            }
        }
        // Group bridges into ladders (consecutive bridges or standard DSSP beta-bulges up to 1×4).
        let mut in_ladder = vec![false; bridges.len()];
        for a in 0..bridges.len() {
            let (i1, j1, par1) = bridges[a];
            for b in (a + 1)..bridges.len() {
                let (i2, j2, par2) = bridges[b];
                if par1 != par2 || res[i1].chain != res[i2].chain || res[j1].chain != res[j2].chain {
                    continue;
                }
                let linked = if par1 {
                    i2 > i1 && j2 > j1 && ((i2 - i1 == 1 && j2 - j1 == 1) || (i2 - i1 <= 2 && j2 - j1 <= 5) || (i2 - i1 <= 5 && j2 - j1 <= 2))
                } else {
                    i2 > i1 && j2 < j1 && ((i2 - i1 == 1 && j1 - j2 == 1) || (i2 - i1 <= 2 && j1 - j2 <= 5) || (i2 - i1 <= 5 && j1 - j2 <= 2))
                };
                if linked {
                    in_ladder[a] = true;
                    in_ladder[b] = true;
                }
            }
        }
        // Extended strands ('E') have priority over isolated bridges ('B'); both yield to 'H'.
        for (idx, &(i, j, _)) in bridges.iter().enumerate() {
            if in_ladder[idx] {
                if ss[i] != 'H' {
                    ss[i] = 'E';
                }
                if ss[j] != 'H' {
                    ss[j] = 'E';
                }
            } else {
                if ss[i] == 'C' {
                    ss[i] = 'B';
                }
                if ss[j] == 'C' {
                    ss[j] = 'B';
                }
            }
        }
        // 3_10 helices ('G'): two consecutive 3-turns on the same chain.
        for i in 1..n.saturating_sub(3) {
            if turn3[i - 1] && turn3[i] && same_chain(i - 1, i + 3) {
                for slot in ss.iter_mut().skip(i).take(3) {
                    if *slot == 'C' {
                        *slot = 'G';
                    }
                }
            }
        }
        // Pi-helices ('I'): two consecutive 5-turns on the same chain.
        for i in 1..n.saturating_sub(5) {
            if turn5[i - 1] && turn5[i] && same_chain(i - 1, i + 5) {
                for slot in ss.iter_mut().skip(i).take(5) {
                    if *slot == 'C' {
                        *slot = 'I';
                    }
                }
            }
        }
        for i in 0..n {
            if ss[i] == 'C' && (turn4[i] || turn3[i] || turn5[i]) {
                ss[i] = 'T';
            }
        }
    }

    // Fallback: Ramachandran / C-alpha geometry when backbone N/C/O or H-bonds are absent.
    if !hbond_found {
        for i in 0..n {
            if let (Some(phi), Some(psi)) = rama[i] {
                if (-100.0..=-30.0).contains(&phi) && (-75.0..=-10.0).contains(&psi) {
                    ss[i] = 'H';
                } else if (-175.0..=-70.0).contains(&phi) && (80.0..=180.0).contains(&psi) {
                    ss[i] = 'E';
                }
            } else if i + 4 < n && same_chain(i, i + 4) && (0..2).all(|k| (4.6..6.0).contains(&bio::dist(res[i + k].ca, res[i + k + 3].ca))) {
                for slot in ss.iter_mut().skip(i).take(5) {
                    *slot = 'H';
                }
            }
        }
    }

    let pts: Vec<[f64; 2]> = rama.iter().filter_map(|&(a, b)| Some([a?, b?])).collect();
    let label: Vec<f64> = ss.iter().zip(&rama).filter(|(_, &(a, b))| a.is_some() && b.is_some()).map(|(&c, _)| match c { 'H' | 'G' | 'I' => 0.0, 'E' | 'B' => 1.0, _ => 2.0 }).collect();
    let hh = ss.iter().filter(|&&c| matches!(c, 'H' | 'G' | 'I')).count();
    let ee = ss.iter().filter(|&&c| matches!(c, 'E' | 'B')).count();
    t.step(
        format!("DSSP: {hh} helix · {ee} strand · {} coil/turn", n.saturating_sub(hh + ee)),
        Frame::Points { pts, path: vec![], segs: vec![], hi: vec![], label },
    );
    (ss, rama)
}

// ---------------------------------------------------------------- Contact Order & Radius of Gyration

/// Relative Contact Order (Plaxco et al. 1998), Radius of Gyration $R_g$, contact count, end-to-end distance.
pub fn contact_order(ca: &[[f64; 3]], cut: f64, min_sep: usize, t: &mut Tracer) -> (f64, f64, usize, f64) {
    let n = ca.len();
    if n == 0 {
        return (0.0, 0.0, 0, 0.0);
    }
    let cm = [0, 1, 2].map(|k| ca.iter().map(|p| p[k]).sum::<f64>() / n as f64);
    let rg = (ca.iter().map(|p| (0..3).map(|k| (p[k] - cm[k]).powi(2)).sum::<f64>()).sum::<f64>() / n as f64).sqrt();
    let end_to_end = bio::dist(ca[0], ca[n - 1]);
    let (mut sep_sum, mut count) = (0usize, 0usize);
    let side = n.min(48);
    let mut m = Mat::new(side, side);
    for i in 0..n {
        for j in i + min_sep..n {
            let d = bio::dist(ca[i], ca[j]);
            t.op(1);
            if d < cut {
                sep_sum += j - i;
                count += 1;
                let (ri, rj) = (i * side / n, j * side / n);
                m.set(ri, rj, 1.0);
                m.set(rj, ri, 1.0);
            }
        }
    }
    let rco = if count > 0 { sep_sum as f64 / (n as f64 * count as f64) } else { 0.0 };
    t.step(format!("RCO {:.4} · Rg {:.2} Å · {count} contacts", rco, rg), Frame::Matrix { m, hi: vec![] });
    (rco, rg, count, end_to_end)
}

// ---------------------------------------------------------------- Local-Frame 3Di-Inspired Structural Alphabet

const ALPHA_3DI: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

/// Build a right-handed orthonormal local backbone frame `(u, nv, w)` at residue `i` (`n >= 3`),
/// using `(ca[0], ca[1], ca[2])` at the N-terminus and `(ca[n-3], ca[n-2], ca[n-1])` at the
/// C-terminus so terminal frames never collapse to `[0, 0, 0]`.
fn local_backbone_frame(ca: &[[f64; 3]], i: usize) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let n = ca.len();
    let (a, b, c) = if i == 0 {
        (ca[0], ca[1], ca[2])
    } else if i + 1 == n {
        (ca[n - 3], ca[n - 2], ca[n - 1])
    } else {
        (ca[i - 1], ca[i], ca[i + 1])
    };
    let u_raw = if i == 0 {
        sub3(b, a)
    } else if i + 1 == n {
        sub3(c, b)
    } else {
        sub3(c, a)
    };
    let un = norm3(u_raw).max(1e-9);
    let u = [u_raw[0] / un, u_raw[1] / un, u_raw[2] / un];

    let mut n_raw = cross3(u, sub3(c, b));
    if norm3(n_raw) < 1e-6 {
        n_raw = cross3(u, sub3(b, a));
    }
    if norm3(n_raw) < 1e-6 {
        // Collinear local triplet: find nearest non-collinear C-alpha to preserve rigid-motion invariance.
        for delta in 2..n {
            for cand in [i.checked_add(delta), i.checked_sub(delta)].into_iter().flatten() {
                if cand < n {
                    let try_n = cross3(u, sub3(ca[cand], ca[i]));
                    if norm3(try_n) >= 1e-6 {
                        n_raw = try_n;
                        break;
                    }
                }
            }
            if norm3(n_raw) >= 1e-6 {
                break;
            }
        }
    }
    let nn = norm3(n_raw);
    let nv = if nn >= 1e-9 {
        [n_raw[0] / nn, n_raw[1] / nn, n_raw[2] / nn]
    } else {
        // Entire chain is a degenerate straight line: construct an arbitrary perpendicular unit vector.
        let ref_v = if u[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let tmp = cross3(u, ref_v);
        let tn = norm3(tmp).max(1e-9);
        [tmp[0] / tn, tmp[1] / tn, tmp[2] / tn]
    };
    let w_raw = cross3(nv, u);
    let wn = norm3(w_raw).max(1e-9);
    let w = [w_raw[0] / wn, w_raw[1] / wn, w_raw[2] / wn];
    (u, nv, w)
}

/// Encode a C-alpha trace into a 20-letter rotation- and translation-invariant local-frame
/// 3Di-inspired geometric structural alphabet (5 tertiary distance bins × 4 local-frame angular
/// quadrants; a geometric local-frame discretization inspired by Foldseek's 3Di, not Foldseek's
/// trained VQ-VAE encoder).
pub fn foldseek_3di_encode(ca: &[[f64; 3]], t: &mut Tracer) -> String {
    let n = ca.len();
    if n < 4 {
        return "A".repeat(n);
    }
    let mut out = String::with_capacity(n);
    for i in 0..n {
        let p_cur = ca[i];
        let (u, _nv, w) = local_backbone_frame(ca, i);

        // Nearest tertiary partner with |j - i| >= 2.
        let mut best_j = None;
        let mut best_d = f64::INFINITY;
        for j in 0..n {
            if i.abs_diff(j) < 2 {
                continue;
            }
            let d = bio::dist(p_cur, ca[j]);
            t.op(1);
            // Break exact/floating-point distance ties deterministically by sequence index.
            if d + 1e-6 < best_d {
                best_d = d;
                best_j = Some(j);
            }
        }
        let code = if let Some(j) = best_j {
            let dv = sub3(ca[j], p_cur);
            let dn = norm3(dv).max(1e-6);
            let cos_u = (dot3(dv, u) / dn).clamp(-1.0, 1.0);
            let cos_w = (dot3(dv, w) / dn).clamp(-1.0, 1.0);
            // Quantize (distance bin 0..5) × (angular quadrant 0..4) -> 20 structural states.
            let d_bin = if best_d < 5.2 { 0 } else if best_d < 6.5 { 1 } else if best_d < 8.5 { 2 } else if best_d < 11.5 { 3 } else { 4 };
            let a_bin = (usize::from(cos_u >= 0.0) << 1) | usize::from(cos_w >= 0.0);
            ALPHA_3DI[(d_bin * 4 + a_bin).min(19)] as char
        } else {
            'A'
        };
        out.push(code);
    }
    t.step(format!("Encoded {} residues into local-frame 3Di-inspired structural alphabet", out.len()), Frame::Text { text: out.clone(), pat: String::new(), at: 0, hi: vec![], table: vec![] });
    out
}

/// Symmetric 20×20 log-odds-style substitution score for the local-frame 3Di-inspired structural
/// alphabet (`state = d_bin * 4 + a_bin`, negative expected random score for local Smith–Waterman).
pub fn structural_3di_score(a: u8, b: u8) -> f64 {
    let idx = |ch: u8| ALPHA_3DI.iter().position(|&x| x == ch.to_ascii_uppercase());
    let (Some(ia), Some(ib)) = (idx(a), idx(b)) else {
        return -2.0;
    };
    let (d1, a1) = (ia / 4, ia % 4);
    let (d2, a2) = (ib / 4, ib % 4);
    let dd = d1.abs_diff(d2);
    let da = (a1 ^ a2).count_ones();
    match (dd, da) {
        (0, 0) => 6.0,
        (0, 1) => 2.0,
        (0, 2) => -2.0,
        (1, 0) => 3.0,
        (1, 1) => 0.0,
        (1, 2) => -3.0,
        (2, 0) => -1.0,
        (2, 1) => -3.0,
        (2, 2) => -5.0,
        (3, 0) => -3.0,
        (3, 1) => -4.0,
        (3, 2) => -6.0,
        (4, 0) => -5.0,
        (4, 1) => -6.0,
        _ => -7.0,
    }
}

/// Local structural Smith–Waterman alignment over two local-frame 3Di-inspired strings using the
/// 20×20 geometric-state substitution matrix (`gap = -4.0`).
pub fn foldseek_3di_align(a: &str, b: &str, t: &mut Tracer) -> (f64, String, String) {
    let (xa, xb) = (a.as_bytes(), b.as_bytes());
    let (n, m) = (xa.len(), xb.len());
    let gap = -4.0f64;
    let mut h = vec![vec![0.0f64; m + 1]; n + 1];
    let mut bt = vec![vec![0u8; m + 1]; n + 1]; // 0=stop, 1=diag, 2=up, 3=left
    let (mut best_s, mut bi, mut bj) = (0.0f64, 0usize, 0usize);
    for i in 1..=n {
        for j in 1..=m {
            let d = h[i - 1][j - 1] + structural_3di_score(xa[i - 1], xb[j - 1]);
            let u = h[i - 1][j] + gap;
            let l = h[i][j - 1] + gap;
            let (v, dir) = if d >= u && d >= l && d > 0.0 {
                (d, 1)
            } else if u >= l && u > 0.0 {
                (u, 2)
            } else if l > 0.0 {
                (l, 3)
            } else {
                (0.0, 0)
            };
            h[i][j] = v;
            bt[i][j] = dir;
            if v > best_s {
                best_s = v;
                bi = i;
                bj = j;
            }
            t.op(1);
        }
    }
    let (mut aa, mut bb) = (Vec::new(), Vec::new());
    let (mut i, mut j) = (bi, bj);
    while i > 0 && j > 0 && bt[i][j] != 0 {
        match bt[i][j] {
            1 => {
                aa.push(xa[i - 1]);
                bb.push(xb[j - 1]);
                i -= 1;
                j -= 1;
            }
            2 => {
                aa.push(xa[i - 1]);
                bb.push(b'-');
                i -= 1;
            }
            _ => {
                aa.push(b'-');
                bb.push(xb[j - 1]);
                j -= 1;
            }
        }
    }
    aa.reverse();
    bb.reverse();
    let sa = String::from_utf8_lossy(&aa).into_owned();
    let sb = String::from_utf8_lossy(&bb).into_owned();
    t.step(format!("Local 3Di-inspired alignment score {best_s:.1}"), Frame::Text { text: sa.clone(), pat: sb.clone(), at: i, hi: vec![], table: vec![] });
    (best_s, sa, sb)
}

// ---------------------------------------------------------------- Protein Physicochemistry

/// Residue monoisotopic/average mass (Da), Kyte–Doolittle hydropathy, and standard side-chain pKa.
fn aa_props(c: char) -> (f64, f64) {
    // (average residue mass minus H2O in Da, Kyte-Doolittle hydropathy)
    match c.to_ascii_uppercase() {
        'A' => (71.0788, 1.8),
        'R' => (156.1875, -4.5),
        'N' => (114.1038, -3.5),
        'D' => (115.0886, -3.5),
        'C' => (103.1388, 2.5),
        'E' => (129.1155, -3.5),
        'Q' => (128.1307, -3.5),
        'G' => (57.0519, -0.4),
        'H' => (137.1411, -3.2),
        'I' => (113.1594, 4.5),
        'L' => (113.1594, 3.8),
        'K' => (128.1741, -3.9),
        'M' => (131.1926, 1.9),
        'F' => (147.1766, 2.8),
        'P' => (97.1167, -1.6),
        'S' => (87.0782, -0.8),
        'T' => (101.1051, -0.7),
        'W' => (186.2132, -0.9),
        'Y' => (163.1760, -1.3),
        'V' => (99.1326, 4.2),
        _ => (110.0, 0.0),
    }
}

/// Net charge at a given pH using Bjellqvist / ExPASy ProtParam residue-specific N- and C-terminal
/// pKa values (Bjellqvist et al. 1993/1994) and Henderson–Hasselbalch side-chain equilibria.
pub fn net_charge_at_ph(seq: &str, ph: f64) -> f64 {
    let mut residues = seq.chars().filter(|c| c.is_ascii_alphabetic()).map(|c| c.to_ascii_uppercase());
    let Some(first) = residues.next() else {
        return 0.0;
    };
    let mut last = first;
    // Residue-specific N-terminal pKa (Bjellqvist / ExPASy).
    let pk_n = match first {
        'A' => 7.59,
        'M' => 7.00,
        'S' => 6.93,
        'P' => 8.36,
        'T' => 6.82,
        'V' => 7.44,
        'E' => 7.70,
        _ => 7.50,
    };
    let mut pos = 1.0 / (1.0 + 10f64.powf(ph - pk_n));
    let mut neg = 0.0;
    let mut add_side = |c: char| match c {
        'K' => pos += 1.0 / (1.0 + 10f64.powf(ph - 10.0)),
        'R' => pos += 1.0 / (1.0 + 10f64.powf(ph - 12.0)),
        'H' => pos += 1.0 / (1.0 + 10f64.powf(ph - 5.98)),
        'D' => neg += 1.0 / (1.0 + 10f64.powf(4.05 - ph)),
        'E' => neg += 1.0 / (1.0 + 10f64.powf(4.45 - ph)),
        'C' => neg += 1.0 / (1.0 + 10f64.powf(9.0 - ph)),
        'Y' => neg += 1.0 / (1.0 + 10f64.powf(10.0 - ph)),
        _ => {}
    };
    add_side(first);
    for c in residues {
        add_side(c);
        last = c;
    }
    // Residue-specific C-terminal pKa (Bjellqvist / ExPASy).
    let pk_c = match last {
        'D' => 4.55,
        'E' => 4.75,
        _ => 3.55,
    };
    neg += 1.0 / (1.0 + 10f64.powf(pk_c - ph));
    pos - neg
}

/// Protein molecular weight (Da), isoelectric point (pI), net charge at pH 7.4, GRAVY,
/// Kyte–Doolittle hydropathy profile, extinction coefficient (280 nm), and aromaticity.
pub fn protein_physicochem(seq: &str, win: usize, t: &mut Tracer) -> Json {
    let clean: String = seq.chars().filter(|c| c.is_ascii_alphabetic()).map(|c| c.to_ascii_uppercase()).collect();
    let n = clean.len();
    if n == 0 {
        return obj! { "length" => 0, "mw_da" => 0.0, "pi" => 7.0, "gravy" => 0.0 };
    }
    let mut mw = 18.01528; // terminal H2O
    let mut kd = Vec::with_capacity(n);
    let (mut n_trp, mut n_tyr, mut n_cys, mut n_arom) = (0usize, 0usize, 0usize, 0usize);
    for c in clean.chars() {
        let (m, h) = aa_props(c);
        mw += m;
        kd.push(h);
        match c {
            'W' => {
                n_trp += 1;
                n_arom += 1;
            }
            'Y' => {
                n_tyr += 1;
                n_arom += 1;
            }
            'F' => n_arom += 1,
            'C' => n_cys += 1,
            _ => {}
        }
        t.op(1);
    }
    let gravy = kd.iter().sum::<f64>() / n as f64;
    let aromaticity = n_arom as f64 / n as f64;
    let ext_reduced = n_trp * 5500 + n_tyr * 1490;
    let ext_oxidized = ext_reduced + (n_cys / 2) * 125;

    // Bisection for isoelectric point pI where net_charge(pI) == 0.
    let (mut lo, mut hi) = (0.0f64, 14.0f64);
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if net_charge_at_ph(&clean, mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        t.op(1);
    }
    let pi = 0.5 * (lo + hi);
    let charge_74 = net_charge_at_ph(&clean, 7.4);

    let w = win.clamp(1, n);
    let mut profile = Vec::with_capacity(n);
    for i in 0..n {
        let a = i.saturating_sub(w / 2);
        let b = (i + w / 2 + 1).min(n);
        profile.push(kd[a..b].iter().sum::<f64>() / (b - a) as f64);
    }
    let xy: Vec<[f64; 2]> = profile.iter().enumerate().map(|(i, &y)| [(i + 1) as f64, y]).collect();
    let tm_marks: Vec<[f64; 2]> = profile.iter().enumerate().filter(|&(_, &v)| v > 1.6).map(|(i, &v)| [(i + 1) as f64, v]).collect();
    t.step(
        format!("MW {:.1} Da · pI {:.2} · GRAVY {:.2} · charge(7.4) {:+.1}", mw, pi, gravy, charge_74),
        Frame::Series { xy, marks: tm_marks },
    );

    obj! {
        "length" => n,
        "mw_da" => mw,
        "pi" => pi,
        "charge_ph74" => charge_74,
        "gravy" => gravy,
        "aromaticity" => aromaticity,
        "ext_280_reduced" => ext_reduced,
        "ext_280_oxidized" => ext_oxidized,
    }
}

// ---------------------------------------------------------------- Demo Structures & Registry Runners

fn demo_helix_backbone(n: usize) -> Vec<BackboneRes> {
    // Ideal right-handed alpha-helix (3.6 res/turn, rise 1.5 Å/res, radius 2.3 Å; phi ≈ -57°, psi ≈ -47°).
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = i as f64 * (100.0f64).to_radians();
        let z = 1.5 * i as f64;
        let ca = [2.3 * a.cos(), 2.3 * a.sin(), z];
        let a_n = a - 0.50;
        let a_c = a + 0.52;
        let n_xyz = [1.55 * a_n.cos(), 1.55 * a_n.sin(), z - 0.55];
        let c_xyz = [1.65 * a_c.cos(), 1.65 * a_c.sin(), z + 0.62];
        let o_xyz = [1.85 * (a_c + 0.08).cos(), 1.85 * (a_c + 0.08).sin(), z + 1.84];
        out.push(BackboneRes {
            chain: "A".into(),
            res_seq: i as i32 + 1,
            res_name: "ALA".into(),
            n: Some(n_xyz),
            ca,
            c: Some(c_xyz),
            o: Some(o_xyz),
            plddt: if i < 2 || i + 2 >= n { 58.0 } else { 94.0 },
        });
    }
    out
}

fn r_plddt(i: &Input, t: &mut Tracer) -> Res {
    let scores: Vec<f64> = if !i.text.is_empty() {
        i.text.split([',', ' ', '\t']).filter_map(|s| s.trim().parse::<f64>().ok()).collect()
    } else {
        // Synthetic two-domain AlphaFold confidence curve with disordered tails & linker.
        (0..40)
            .map(|k| if k < 6 || (18..24).contains(&k) || k >= 34 { 38.0 + (k % 5) as f64 * 1.5 } else { 92.0 - (k % 4) as f64 * 1.2 })
            .collect()
    };
    let rep = plddt_profile(&scores, i.p("window", 5.0) as usize, t);
    Ok(rep.to_json())
}

fn r_pae(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("n", 36.0) as usize).clamp(16, 120);
    let mid = n / 2;
    let mut pae = vec![vec![24.0; n]; n];
    for r in 0..n {
        for c in 0..n {
            let same = (r < mid - 2 && c < mid - 2) || (r >= mid + 2 && c >= mid + 2);
            pae[r][c] = if r == c { 0.4 } else if same { 1.8 + (r.abs_diff(c) as f64 * 0.12).min(3.5) } else { 22.0 };
        }
    }
    let rep = analyze_pae_traced(&pae, i.p("sub_cutoff", 7.0), i.p("merge_cutoff", 15.0), t);
    Ok(rep.to_json())
}

fn r_tm(i: &Input, t: &mut Tracer) -> Res {
    let bb = demo_helix_backbone(24);
    let p: Vec<[f64; 3]> = bb.iter().map(|r| r.ca).collect();
    let ang = i.p("angle", 45.0).to_radians();
    let noise = i.p("noise", 0.35);
    let q: Vec<[f64; 3]> = p
        .iter()
        .enumerate()
        .map(|(k, a)| [ang.cos() * a[0] - ang.sin() * a[2] + 4.0 + noise * ((k as f64).sin()), a[1] - 1.5, ang.sin() * a[0] + ang.cos() * a[2] + 1.0])
        .collect();
    let cmp = tm_align_coords(&p, &q, t);
    Ok(cmp.to_json())
}

fn r_lddt(i: &Input, t: &mut Tracer) -> Res {
    let bb = demo_helix_backbone(24);
    let p: Vec<[f64; 3]> = bb.iter().map(|r| r.ca).collect();
    let noise = i.p("noise", 0.4);
    let q: Vec<[f64; 3]> = p.iter().enumerate().map(|(k, a)| [a[0] + noise * (k as f64 * 1.3).cos(), a[1] + noise * (k as f64 * 0.7).sin(), a[2]]).collect();
    let (g, per) = lddt_coords(&p, &q, i.p("radius", 15.0), t);
    Ok(obj! { "lddt" => g, "min_residue" => per.iter().copied().fold(f64::INFINITY, f64::min), "residues" => per.len() })
}

fn r_dssp(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("n", 20.0) as usize).clamp(6, 120);
    let bb = demo_helix_backbone(n);
    let (ss, _) = dssp_backbone(&bb, t);
    let s: String = ss.into_iter().collect();
    let h = s.chars().filter(|&c| matches!(c, 'H' | 'G' | 'I')).count();
    let e_cnt = s.chars().filter(|&c| matches!(c, 'E' | 'B')).count();
    Ok(obj! { "ss" => s, "helix" => h, "strand" => e_cnt, "coil" => n.saturating_sub(h + e_cnt) })
}

fn r_rco(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("n", 30.0) as usize).clamp(8, 120);
    let ca: Vec<[f64; 3]> = (0..n)
        .map(|k| {
            let a = k as f64 * 0.65;
            [6.0 * a.cos(), 6.0 * a.sin(), 0.9 * k as f64]
        })
        .collect();
    let (rco, rg, contacts, ee) = contact_order(&ca, i.p("cutoff", 8.0), 4, t);
    Ok(obj! { "rco" => rco, "rg" => rg, "contacts" => contacts, "end_to_end" => ee })
}

fn r_3di(i: &Input, t: &mut Tracer) -> Res {
    let bb = demo_helix_backbone((i.p("n", 20.0) as usize).clamp(8, 80));
    let ca: Vec<[f64; 3]> = bb.iter().map(|r| r.ca).collect();
    let s1 = foldseek_3di_encode(&ca, t);
    // Rotate & translate the same helix — 3Di encoding must be rotation/translation invariant!
    let ang = 1.1f64;
    let ca2: Vec<[f64; 3]> = ca.iter().map(|p| [ang.cos() * p[0] - ang.sin() * p[1] + 12.0, ang.sin() * p[0] + ang.cos() * p[1] - 5.0, p[2] + 3.0]).collect();
    let s2 = foldseek_3di_encode(&ca2, &mut Tracer::quiet());
    let (score, a, b) = foldseek_3di_align(&s1, &s2, t);
    Ok(obj! { "seq_a" => s1, "seq_b" => s2, "score" => score, "aligned_a" => a, "aligned_b" => b })
}

fn r_phys(i: &Input, t: &mut Tracer) -> Res {
    let seq = if i.text.is_empty() { "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH" } else { &i.text };
    Ok(protein_physicochem(seq, i.p("window", 7.0) as usize, t))
}

const F: &str = "bioinformatics";

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    use Shape::{Matrix as SM, Params as SP, Text as ST};
    vec![
        e("bio.plddt_confidence", "AlphaFold pLDDT & disorder profile", F, "structure quality assessment", Series, ST, "O(n)", "O(n)", r_plddt)
            .param("window", 5.0, 1.0, 25.0, "smoothing window")
            .about("Profiles AlphaFold per-residue pLDDT confidence bands and detects intrinsically disordered regions (IDRs). | Buckets residues into Very High (≥90), Confident (70–90), Low (50–70), and Very Low (<50) and flags contiguous disordered runs. | Direct AlphaFold Database interpretation metric.")
            .refs("Jumper et al. 2021, Nature 596:583; Varadi et al. 2022, NAR 50:D439")
            .related("bio.pae_domains,bio.lddt")
            .eq("\\overline{\\mathrm{pLDDT}} = \\frac{1}{L}\\sum_{i=1}^{L} \\mathrm{pLDDT}_i"),
        e("bio.pae_domains", "AlphaFold PAE domain segmentation", F, "domain boundary detection", Matrix, SM, "O(n²)", "O(n²)", r_pae)
            .param("n", 36.0, 16.0, 120.0, "residues")
            .param("sub_cutoff", 7.0, 2.0, 15.0, "sub-domain PAE cutoff (Å)")
            .param("merge_cutoff", 15.0, 5.0, 25.0, "inter-domain merge cutoff (Å)")
            .about("Detects rigidly folded protein domains (including discontinuous/inserted domains) from an AlphaFold Predicted Aligned Error (PAE) matrix. | Builds a weighted residue-affinity graph from low mutual PAE pairs, clusters communities via Leiden, and merges domains with confident interfaces. | Separates rigid contiguous or discontinuous domains from flexible linkers.")
            .refs("Varadi et al. 2022, NAR 50:D439; Jumper et al. 2021, Nature 596:583; Croll 2022")
            .related("bio.plddt_confidence,bio.contact_order")
            .eq("\\mathrm{PAE}_{i,j} = \\mathbb{E}[\\|\\mathbf{x}_j^{\\text{pred}} - \\mathbf{x}_j^{\\text{true}}\\|_{T_i}]"),
        e("bio.tm_score", "TM-score & GDT-TS structural alignment", F, "structure alignment", Series, SP, "O(n)", "O(n)", r_tm)
            .param("angle", 45.0, 0.0, 180.0, "test rotation (deg)")
            .param("noise", 0.35, 0.0, 5.0, "coordinate perturbation (Å)")
            .about("Length-normalized fold similarity metric (TM-score) and CASP GDT-TS via iterative Kabsch superposition. | Iteratively re-superposes well-aligned residue subsets to maximize the length-scaled Lorentzian overlap score. | TM-score > 0.5 indicates same fold regardless of protein length.")
            .refs("Zhang & Skolnick 2004, Proteins 57:702")
            .related("bio.kabsch,bio.lddt")
            .eq("\\mathrm{TM} = \\max \\frac{1}{L}\\sum_{i=1}^{L} \\frac{1}{1 + (d_i / d_0(L))^2}"),
        e("bio.lddt", "lDDT local distance difference test", F, "structure quality assessment", Series, SP, "O(n²)", "O(n)", r_lddt)
            .param("radius", 15.0, 5.0, 30.0, "inclusion radius R0 (Å)")
            .param("noise", 0.4, 0.0, 5.0, "coordinate noise (Å)")
            .about("Superposition-free local accuracy score that AlphaFold's pLDDT directly predicts. | Measures the fraction of pairwise inter-residue distances within R0 preserved to 0.5, 1, 2, and 4 Å. | Insensitive to inter-domain hinge movement.")
            .refs("Mariani et al. 2013, Bioinformatics 29:2722")
            .related("bio.plddt_confidence,bio.tm_score")
            .eq("\\mathrm{lDDT}_i = \\frac{1}{4|N_i|}\\sum_{j\\in N_i}\\sum_{\\tau\\in\\{0.5,1,2,4\\}} \\mathbb{1}[|d_{ij}-d_{ij}^*|<\\tau]"),
        e("bio.dssp_ss", "DSSP secondary structure & Ramachandran", F, "secondary structure assignment", Points, SP, "O(n²)", "O(n)", r_dssp)
            .param("n", 20.0, 6.0, 120.0, "residues")
            .about("Assigns alpha-helices, beta-strands, turns, and Ramachandran (phi, psi) backbone torsion angles from 3-D coordinates. | Evaluates backbone C=O···H-N electrostatic hydrogen-bond energies (E < −0.5 kcal/mol) and dihedral angles. | Falls back to Ramachandran/C-alpha geometry for C-alpha-only files.")
            .refs("Kabsch & Sander 1983, Biopolymers 22:2577")
            .related("bio.contact_order,bio.foldseek_3di")
            .eq("E = 0.084\\cdot 332\\left(\\frac{1}{r_{ON}}+\\frac{1}{r_{CH}}-\\frac{1}{r_{OH}}-\\frac{1}{r_{CN}}\\right)"),
        e("bio.contact_order", "Relative contact order & radius of gyration", F, "protein folding topology", Matrix, SP, "O(n²)", "O(n²)", r_rco)
            .param("n", 30.0, 8.0, 120.0, "residues")
            .param("cutoff", 8.0, 4.0, 15.0, "contact distance cutoff (Å)")
            .about("Quantifies protein fold compactness (Rg) and average sequence separation of 3-D contacts (RCO). | Higher Relative Contact Order strongly correlates with slower experimental two-state folding rates. | Computes full C-alpha contact map.")
            .refs("Plaxco, Simons & Baker 1998, J Mol Biol 277:985")
            .related("bio.pae_domains,bio.dssp_ss")
            .eq("\\mathrm{RCO} = \\frac{1}{L\\cdot N_c}\\sum_{(i,j)\\in C} |i-j|"),
        e("bio.foldseek_3di", "Local-frame 3Di-inspired structural alphabet", F, "structure search", Text, SP, "O(n²)", "O(n²)", r_3di)
            .param("n", 20.0, 8.0, 80.0, "residues")
            .about("Turns a 3-D protein backbone into a 20-letter rotation-invariant geometric structural sequence and aligns it locally with a 20×20 state substitution matrix. | Quantizes each residue's nearest non-sequential 3-D partner into 5 distance bins × 4 local backbone-frame angular quadrants (inspired by Foldseek's 3Di, not Foldseek's trained VQ-VAE neural encoder). | Local-frame 3Di-inspired geometric alphabet.")
            .refs("van Kempen et al. 2024, Nature Biotechnology 42:243 (3Di concept)")
            .related("bio.tm_score,bio.smith_waterman")
            .eq("s_i = Q\\bigl(d_{i,j^*},\\,\\cos\\theta_u,\\,\\cos\\theta_w\\bigr)\\in\\Sigma_{20}"),
        e("bio.protein_physicochem", "Protein hydropathy, MW & isoelectric point", F, "sequence physicochemistry", Series, ST, "O(n)", "O(n)", r_phys)
            .param("window", 7.0, 1.0, 25.0, "Kyte–Doolittle window")
            .about("Computes protein molecular weight, exact isoelectric point (pI), net charge at pH 7.4, GRAVY, extinction coefficient, and hydropathy profile. | Solves Henderson–Hasselbalch charge balance by bisection and slides a Kyte–Doolittle hydropathy window to spot hydrophobic transmembrane segments. |")
            .refs("Kyte & Doolittle 1982, J Mol Biol 157:105")
            .related("bio.plddt_confidence")
            .eq("q(\\mathrm{pH}) = \\sum_{k}\\frac{1}{1+10^{\\mathrm{pH}-\\mathrm{p}K_k^+}} - \\sum_{m}\\frac{1}{1+10^{\\mathrm{p}K_m^- - \\mathrm{pH}}}"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plddt_and_pae_detect_domains_and_idrs() {
        let mut scores = vec![94.0; 25];
        scores.extend(vec![35.0; 10]); // IDR 26..=35
        scores.extend(vec![88.0; 25]);
        let rep = analyze_plddt(&scores);
        assert_eq!(rep.n, 60);
        assert_eq!(rep.idr_regions, vec![(26, 35)]);
        assert!(rep.frac_very_high > 0.4);
        assert!(rep.frac_very_low > 0.15);

        // Two rigid 20-residue domains separated by a 4-residue flexible linker (n = 44).
        let n = 44;
        let mut pae = vec![vec![25.0; n]; n];
        for r in 0..n {
            for c in 0..n {
                let d1 = r < 20 && c < 20;
                let d2 = r >= 24 && c >= 24;
                if d1 || d2 {
                    pae[r][c] = 1.5;
                }
            }
        }
        let prep = analyze_pae(&pae);
        assert_eq!(prep.domains.len(), 2, "got {:?}", prep.domains);
        assert_eq!((prep.domains[0].start, prep.domains[0].end), (1, 20));
        assert_eq!((prep.domains[1].start, prep.domains[1].end), (25, 44));
        assert!(prep.inter_domain_pae[0].2 > 20.0);
    }

    #[test]
    fn tm_score_lddt_and_3di_are_rigid_motion_invariant() {
        let bb = demo_helix_backbone(24);
        let p: Vec<[f64; 3]> = bb.iter().map(|r| r.ca).collect();
        let ang = 1.23f64;
        let q: Vec<[f64; 3]> = p.iter().map(|a| [ang.cos() * a[0] - ang.sin() * a[2] + 9.0, a[1] - 4.0, ang.sin() * a[0] + ang.cos() * a[2] + 2.0]).collect();

        let cmp = tm_align_coords(&p, &q, &mut Tracer::quiet());
        assert!((cmp.tm_score - 1.0).abs() < 1e-6, "tm={}", cmp.tm_score);
        assert!((cmp.gdt_ts - 1.0).abs() < 1e-6);
        assert!(cmp.rmsd < 1e-6);
        assert!((cmp.lddt - 1.0).abs() < 1e-6);

        let s1 = foldseek_3di_encode(&p, &mut Tracer::quiet());
        let s2 = foldseek_3di_encode(&q, &mut Tracer::quiet());
        assert_eq!(s1, s2, "3Di must be rigid-motion invariant");
    }

    #[test]
    fn dssp_rco_and_physicochem_match_textbook_values() {
        let bb = demo_helix_backbone(18);
        let (ss, rama) = dssp_backbone(&bb, &mut Tracer::quiet());
        assert!(ss.iter().filter(|&&c| c == 'H').count() >= 10, "ss={ss:?}");
        assert!(rama[5].0.is_some() && rama[5].1.is_some());

        let ca: Vec<[f64; 3]> = bb.iter().map(|r| r.ca).collect();
        let (rco, rg, contacts, _) = contact_order(&ca, 8.0, 3, &mut Tracer::quiet());
        assert!(rco > 0.0 && rg > 3.0 && contacts > 10);

        // Poly-Lysine is strongly basic (pI > 9.5); poly-Aspartate is strongly acidic (pI < 3.5).
        let pk = protein_physicochem("KKKKKKKKKK", 5, &mut Tracer::quiet());
        let pd = protein_physicochem("DDDDDDDDDD", 5, &mut Tracer::quiet());
        assert!(pk.get("pi").and_then(Json::as_f64).unwrap() > 9.5);
        assert!(pd.get("pi").and_then(Json::as_f64).unwrap() < 3.5);
        assert!(pk.get("charge_ph74").and_then(Json::as_f64).unwrap() > 8.0);
        assert!(pd.get("charge_ph74").and_then(Json::as_f64).unwrap() < -8.0);
        // Bjellqvist / ExPASy residue-specific N- and C-terminal pKa differentiation:
        // N-terminal Pro (pKa 8.36) is more positively charged at pH 7.4 than N-terminal Thr (pKa 6.82).
        assert!(net_charge_at_ph("PAAA", 7.4) > net_charge_at_ph("TAAA", 7.4) + 0.5);
        // C-terminal Glu (pKa 4.75) is less negatively charged at pH 4.0 than C-terminal Ala (pKa 3.55).
        assert!(net_charge_at_ph("AAAE", 4.0) > net_charge_at_ph("AAAA", 4.0) + 0.3);
        assert_eq!(net_charge_at_ph("", 7.4), 0.0);
    }

    #[test]
    fn pae_leiden_detects_discontinuous_inserted_domains() {
        // Domain A = residues 0..15 U 35..50 (inserted Domain B = 17..33), linkers at 15..17 and 33..35.
        let n = 50;
        let mut pae = vec![vec![24.0; n]; n];
        for r in 0..n {
            for c in 0..n {
                let in_a = |i: usize| !(15..35).contains(&i);
                let in_b = |i: usize| (17..33).contains(&i);
                if (in_a(r) && in_a(c)) || (in_b(r) && in_b(c)) {
                    pae[r][c] = 1.6;
                }
            }
        }
        let rep = analyze_pae(&pae);
        assert_eq!(rep.domains.len(), 2, "got {:?}", rep.domains);
        assert_eq!(rep.domains[0].segments, vec![(1, 15), (36, 50)]);
        assert_eq!(rep.domains[1].segments, vec![(18, 33)]);
        assert_eq!(rep.residue_domain[0], Some(0));
        assert_eq!(rep.residue_domain[49], Some(0));
        assert_eq!(rep.residue_domain[20], Some(1));
        assert_eq!(rep.residue_domain[15], None);
        assert!(rep.domains[0].mean_intra_pae < 3.0);
        assert!(rep.inter_domain_pae[0].2 > 20.0);
    }

    #[test]
    fn gdt_ts_independent_cutoffs_l_target_and_nw_alignment() {
        // Full 60-res reference vs 15-res exact fragment: TM-score must normalize by L_target=60 (not 15).
        let full = demo_helix_backbone(60);
        let full_ca: Vec<[f64; 3]> = full.iter().map(|r| r.ca).collect();
        let frag = &full_ca[..15];
        let cmp = tm_align_coords(frag, &full_ca, &mut Tracer::quiet());
        assert!(cmp.tm_score < 0.35, "fragment TM-score should be normalized by L_target=60, got {}", cmp.tm_score);
        assert!(cmp.gdt_ts <= 0.25 + 1e-6, "fragment GDT-TS should be <= 15/60, got {}", cmp.gdt_ts);

        // Two-domain hinge movement: 1 Å superposition aligns Domain 1 tightly, while 8 Å can capture both.
        let mut ref_pts = Vec::new();
        let mut mod_pts = Vec::new();
        for i in 0..20 {
            let a = i as f64 * 1.1;
            let p = [3.0 * a.cos(), 3.0 * a.sin(), 1.5 * i as f64];
            ref_pts.push(p);
            mod_pts.push(p);
        }
        for i in 0..20 {
            let a = i as f64 * 1.1;
            let p = [3.0 * a.cos(), 3.0 * a.sin(), 35.0 + 1.5 * i as f64];
            ref_pts.push(p);
            // Translate second domain by 5 Å -> outside 1/2/4 Å when domain 1 is aligned, but within 8 Å if balanced!
            mod_pts.push([p[0] + 5.0, p[1], p[2]]);
        }
        let hinge = tm_align_coords(&mod_pts, &ref_pts, &mut Tracer::quiet());
        assert!(hinge.gdt_ts > 0.65, "independent-cutoff GDT-TS should capture both domains at 8 Å, got {}", hinge.gdt_ts);

        // compare_structures with offset residue numbering falls back to NW alignment cleanly.
        let make_struct = |offset: i32, shift: f64| -> Structure {
            let seq = ["ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU", "MET", "ASN", "PRO", "GLN", "ARG", "SER"];
            let mut s = Structure::default();
            for (i, &rn) in seq.iter().enumerate() {
                let a = i as f64 * 1.74;
                s.atoms.push(bio::Atom {
                    serial: i as u32 + 1,
                    name: "CA".into(),
                    res_name: rn.into(),
                    chain: "A".into(),
                    res_seq: offset + i as i32,
                    xyz: [2.3 * a.cos() + shift, 2.3 * a.sin(), 1.5 * i as f64],
                    element: "C".into(),
                    b: 90.0,
                    hetero: false,
                });
            }
            s
        };
        let s_pred = make_struct(1, 5.0);
        let s_exp = make_struct(101, 0.0);
        let sc = compare_structures(&s_pred, &s_exp);
        assert_eq!(sc.n_aligned, 16);
        assert!((sc.tm_score - 1.0).abs() < 1e-6, "NW-paired tm={}", sc.tm_score);
    }

    #[test]
    fn dssp_proline_chain_breaks_and_3di_terminal_frames() {
        // Proline inside an alpha helix lacks amide H -> breaks turn4 donors at those residues.
        let mut bb = demo_helix_backbone(20);
        for r in &mut bb[8..13] {
            r.res_name = "PRO".into();
        }
        let (ss_pro, _) = dssp_backbone(&bb, &mut Tracer::quiet());
        assert_eq!(ss_pro[3], 'H', "N-terminal ALA helix remains H: {ss_pro:?}");
        assert_ne!(ss_pro[9], 'H', "PRO-broken core must not be H: {ss_pro:?}");

        // Chain break at residue 8 prevents helices from bridging across A->B.
        let mut bb_break = demo_helix_backbone(16);
        for r in bb_break.iter_mut().skip(8) {
            r.chain = "B".into();
        }
        let (ss_br, _) = dssp_backbone(&bb_break, &mut Tracer::quiet());
        assert_ne!(ss_br[7], 'H', "last residue of chain A cannot bridge into chain B: {ss_br:?}");
        assert_ne!(ss_br[8], 'H', "first residue of chain B cannot bridge from chain A: {ss_br:?}");

        // Synthetic isolated antiparallel beta-bridge -> 'B'; two consecutive bridges -> 'E'.
        let make_res = |idx: i32, c: [f64; 3], o: [f64; 3], n: [f64; 3]| BackboneRes {
            chain: "A".into(),
            res_seq: idx,
            res_name: "ALA".into(),
            n: Some(n),
            ca: [n[0], n[1], n[2] + 1.0],
            c: Some(c),
            o: Some(o),
            plddt: 95.0,
        };
        let mut bridge_bb: Vec<BackboneRes> = (0..12)
            .map(|k| make_res(k + 1, [k as f64 * 20.0, 0.0, 0.0], [k as f64 * 20.0, 1.23, 0.0], [k as f64 * 20.0 + 1.0, 0.0, 0.0]))
            .collect();
        // Place residue 2 (C=O pointing +y, H pointing -y) opposite residue 8 (C=O pointing -y, H pointing +y) at ~2.9 Å N..O.
        bridge_bb[1].c = Some([0.0, 0.0, 0.0]);
        bridge_bb[1].o = Some([0.0, 1.23, 0.0]);
        bridge_bb[2].n = Some([0.0, 2.9, 0.0]); // H along C1-O1 = (0, -1, 0) -> H2 at (0, 1.89, 0)
        bridge_bb[2].c = Some([3.0, 2.9, 0.0]);
        bridge_bb[2].o = Some([3.0, 1.67, 0.0]);
        bridge_bb[7].c = Some([3.0, 0.0, 0.0]);
        bridge_bb[7].o = Some([3.0, -1.23, 0.0]);
        bridge_bb[8].n = Some([3.0, -1.2, 0.0]); // H8 along C7-O7 = (0, +1, 0) -> H8 at (3, -0.19, 0) -> donor to O2(3, 1.67)
        bridge_bb[8].c = Some([0.0, -1.2, 0.0]);
        bridge_bb[8].o = Some([0.0, 0.03, 0.0]); // acceptor for H2(0, 1.89)
        let (ss_b, _) = dssp_backbone(&bridge_bb, &mut Tracer::quiet());
        assert_eq!(ss_b[2], 'B', "isolated single bridge should be 'B', got {ss_b:?}");
        assert_eq!(ss_b[8], 'B', "isolated single bridge partner should be 'B', got {ss_b:?}");

        // Synthetic ideal pi-helix (4.4 res/turn, i+5 -> i H-bond) -> 'I'.
        let pi_bb: Vec<BackboneRes> = (0..16)
            .map(|i| {
                let a = i as f64 * (82.0f64).to_radians();
                let z = 1.15 * i as f64;
                let ca = [2.8 * a.cos(), 2.8 * a.sin(), z];
                let a_n = a - 0.42;
                let a_c = a + 0.44;
                BackboneRes {
                    chain: "A".into(),
                    res_seq: i + 1,
                    res_name: "ALA".into(),
                    n: Some([2.1 * a_n.cos(), 2.1 * a_n.sin(), z - 0.45]),
                    ca,
                    c: Some([2.2 * a_c.cos(), 2.2 * a_c.sin(), z + 0.50]),
                    o: Some([2.25 * (a_c + 0.05).cos(), 2.25 * (a_c + 0.05).sin(), z + 1.73]),
                    plddt: 95.0,
                }
            })
            .collect();
        let (ss_pi, _) = dssp_backbone(&pi_bb, &mut Tracer::quiet());
        assert!(ss_pi.contains(&'I'), "5-turn pi-helix should assign 'I', got {ss_pi:?}");

        // Terminal local frames (i=0 and i=n-1) must be unit orthonormal (never [0,0,0]).
        let ca: Vec<[f64; 3]> = demo_helix_backbone(12).iter().map(|r| r.ca).collect();
        for i in [0, 1, ca.len() - 2, ca.len() - 1] {
            let (u, nv, w) = local_backbone_frame(&ca, i);
            assert!((norm3(u) - 1.0).abs() < 1e-6 && (norm3(nv) - 1.0).abs() < 1e-6 && (norm3(w) - 1.0).abs() < 1e-6, "degenerate frame at i={i}");
            assert!(dot3(u, nv).abs() < 1e-6 && dot3(u, w).abs() < 1e-6 && dot3(nv, w).abs() < 1e-6);
        }
        // Substitution matrix: exact match > adjacent state > distant state.
        assert!(structural_3di_score(b'A', b'A') > structural_3di_score(b'A', b'C'));
        assert!(structural_3di_score(b'A', b'C') > structural_3di_score(b'A', b'Y'));
    }
}
