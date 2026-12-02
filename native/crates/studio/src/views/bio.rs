//! Bioinformatics (ROADMAP 6v): open sequence / alignment / variant / feature / structure / tree
//! files (readers in `core::bio`), see QC, a track browser, a C-alpha structure viewer with its
//! contact map, a tree, a pairwise alignment with its DP table, run the bio algorithms
//! (`analysis::bio`, also in the Algorithms registry through `analysis::bio::register`) and a
//! protein language model (`engine::bio_esm`: contacts from attention, mutation scan). The
//! structure (with contacts or the model's predicted contacts) and the alignment landscape are the
//! view's 3-D scene (`View::scene`).

use modeldive_analysis::{algo, bio as balgo};
use modeldive_core::bio::{self, Feature, Qc, Sam, Structure, Tree, Variant};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{header, segmented, ActionSpec, View};
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Node, Scene};
use crate::{Ctx, ModelKind};

const TABS: [&str; 7] = ["Files", "Alignment", "Structure", "Tree", "Algorithms", "Protein model", "Genome browser"];
/// The ids of `analysis::bio::entries()` (checked by a test).
pub const ALGO_IDS: [&str; 25] = [
    "bio.needleman_wunsch", "bio.smith_waterman", "bio.gotoh", "bio.banded", "bio.kmer", "bio.fm_index", "bio.seed_extend", "bio.de_bruijn", "bio.upgma",
    "bio.neighbor_joining", "bio.viterbi", "bio.forward_backward", "bio.profile_hmm", "bio.gibbs_motif", "bio.nussinov", "bio.zuker", "bio.kabsch", "bio.single_cell",
    "bio.progressive_msa", "bio.blast", "bio.olc", "bio.variant_caller", "bio.ml_phylogeny", "bio.leiden", "bio.zuker_turner",
];
const TAB_KEYS: [&str; 7] = ["files", "alignment", "structure", "tree", "algorithms", "protein", "genome"];

#[derive(Default)]
enum Opened {
    #[default]
    None,
    Seqs(Qc, bool),
    Sam(Sam),
    Vcf(Vec<Variant>),
    Features(Vec<Feature>),
    Structure(Structure),
    Tree(Tree),
    /// AnnData: the matrix summary, UMAP, clusters, the label column (name, categories, labels).
    Cells(Box<Cells>),
    /// mzML spectra and the selected one.
    Spectra(Vec<modeldive_core::bio_mzml::Spectrum>, usize),
}

pub struct Cells {
    pub n: usize,
    pub genes: usize,
    pub umap: Vec<[f32; 2]>,
    pub pcs: Vec<Vec<f64>>,
    pub clusters: Vec<usize>,
    pub labels: Option<(String, Vec<String>, Vec<usize>)>,
    pub ari: Option<f64>,
}

pub fn cells_of(a: &modeldive_core::bio_h5ad::AnnData) -> Cells {
    let x: Vec<Vec<f64>> = a.x.iter().map(|r| r.iter().map(|&v| v as f64).collect()).collect();
    let (pcs, umap, clusters) = modeldive_analysis::bio3::sc_pipeline(&x, 7);
    let labels = a.labels();
    let ari = labels.as_ref().map(|l| balgo::ari(&clusters, &l.2));
    Cells { n: x.len(), genes: a.var_names.len(), umap, pcs, clusters, labels, ari }
}

pub struct Bio {
    tab: usize,
    path: String,
    summary: Option<Json>,
    opened: Opened,
    error: Option<String>,
    choosing: bool,
    a: String,
    b: String,
    aln: Option<balgo::Aln>,
    dp: Vec<Vec<f64>>,
    structure: Option<Structure>,
    tree: Option<Tree>,
    angle: f32,
    /// Structure viewer: tilt, zoom, picked residue and the last drag point.
    pitch: f32,
    zoom: f32,
    pick: Option<usize>,
    drag: Option<(f32, f32)>,
    /// Alignment brushing: selected column range and the anchor column of a drag.
    brush: Option<(usize, usize)>,
    brush_anchor: Option<usize>,
    /// Replay: the traced step shown (None = last).
    replay: Option<usize>,
    algo_pick: usize,
    algo_out: Option<algo::Run>,
    esm_path: String,
    esm_seq: String,
    esm: Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>,
    genome: super::bio_genome::Genome,
    /// Per-residue attention received (last layer, mean over heads), from the protein model.
    esm_attn: Vec<f32>,
    /// Structure viewer on `f3d::Stage`: representations shown, and the flat 2-D fallback.
    mol: super::bio_mol3d::MolStyle,
    stage: super::f3d::Stage,
    stage_down: Option<(f32, f32)>,
    flat: bool,
}

impl Default for Bio {
    fn default() -> Self {
        Bio {
            tab: std::env::var("MODELDIVE_BIO_TAB").ok().and_then(|t| TAB_KEYS.iter().position(|k| *k == t)).unwrap_or(0),
            path: String::new(),
            summary: None,
            opened: Opened::None,
            error: None,
            choosing: false,
            a: "GATTACA".into(),
            b: "GCATGCU".into(),
            aln: None,
            dp: Vec::new(),
            structure: None,
            tree: None,
            angle: 0.6,
            pitch: 0.35,
            zoom: 1.0,
            pick: None,
            drag: None,
            brush: None,
            brush_anchor: None,
            replay: None,
            algo_pick: 0,
            algo_out: None,
            esm_path: std::env::var("MODELDIVE_BIO_ESM").unwrap_or_default(),
            esm_seq: "MKTAYIAKQRQISFVKSHFSRQ".into(),
            esm: None,
            genome: super::bio_genome::Genome::default(),
            esm_attn: Vec::new(),
            mol: std::env::var("MODELDIVE_BIO_STYLE").ok().and_then(|v| super::bio_mol3d::MolStyle::parse(&v).ok()).unwrap_or_default(),
            stage: super::f3d::Stage::with_nav(),
            stage_down: None,
            flat: std::env::var("MODELDIVE_BIO_FLAT").is_ok(),
        }
    }
}

impl Bio {
    pub fn open(&mut self, path: &str) {
        self.path = path.to_string();
        self.error = None;
        // Big BAM / CRAM / bgzip VCF-GFF-BED (or any with an index next to it): read through the index.
        if let Some(k) = indexed_kind(path) {
            let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let has_idx = [".bai", ".csi", ".tbi", ".crai"].iter().any(|x| std::path::Path::new(&format!("{path}{x}")).exists())
                || path.strip_suffix(".bam").map(|p| std::path::Path::new(&format!("{p}.bai")).exists() || std::path::Path::new(&format!("{p}.csi")).exists()).unwrap_or(false)
                || path.strip_suffix(".cram").map(|p| std::path::Path::new(&format!("{p}.crai")).exists()).unwrap_or(false);
            if size > BIG_FILE || (has_idx && std::env::var("MODELDIVE_BIO_WHOLE").is_err()) {
                match self.genome.open_indexed(k, path) {
                    Ok(m) => {
                        self.summary = Some(obj! { "file" => path, "format" => k, "bytes" => size as f64, "opened" => m, "genome" => self.genome.data() });
                        self.opened = Opened::None;
                        self.tab = 6;
                    }
                    Err(e) => self.error = Some(e),
                }
                return;
            }
        }
        let data = match std::fs::read(path) {
            Ok(d) => d,
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        let raw = bio::gunzip(&data).unwrap_or_default();
        let kind = bio::sniff(path, &raw);
        if let Some(k) = kind {
            if let Err(e) = self.genome.add_file(k, &raw, &data) {
                self.error = Some(e);
            }
        }
        let mut cram_summary: Option<Json> = None;
        let r: Result<Opened, String> = match kind {
            Some("fasta") => bio::read_fasta(&raw).map(|v| Opened::Seqs(bio::qc(&v), false)),
            Some("fastq") => bio::read_fastq(&raw).map(|v| Opened::Seqs(bio::qc(&v), true)),
            Some("sam") => bio::read_sam(&raw).map(Opened::Sam),
            Some("bam") => bio::read_bam(&data).map(Opened::Sam),
            Some("cram") => bio::read_cram_with_refs(&data, &self.genome.refs).map(|c| {
                let mapped = c.sam.recs.iter().filter(|rec| rec.flag & 4 == 0).count();
                cram_summary = Some(obj! {
                    "format" => "CRAM",
                    "version" => format!("{}.{}", c.major, c.minor),
                    "references" => Json::Array(c.sam.refs.iter().map(|(n, l)| obj! { "name" => n.as_str(), "length" => *l }).collect()),
                    "records" => c.sam.recs.len(),
                    "mapped" => mapped,
                    "missing_reference" => c.missing_ref_slices > 0,
                    "embedded_reference" => c.used_embedded_ref,
                    "codecs" => c.codecs_used.join(", "),
                });
                Opened::Sam(c.sam)
            }),
            Some("vcf") => bio::read_vcf(&raw).map(|v| Opened::Vcf(v.vars)),
            Some("bcf") => modeldive_core::bio_bin::read_bcf(&data).map(|v| Opened::Vcf(v.vars)),
            Some("gff") => bio::read_gff(&raw).map(Opened::Features),
            Some("bed") => bio::read_bed(&raw).map(Opened::Features),
            Some("pdb") => bio::read_pdb(&raw).map(Opened::Structure),
            Some("h5ad") => modeldive_core::bio_h5ad::read_h5ad(&data).map(|a| Opened::Cells(Box::new(cells_of(&a)))),
            Some("mzml") => modeldive_core::bio_mzml::read_mzml(&raw).map(|s| Opened::Spectra(s, 0)),
            Some("mmcif") => bio::read_mmcif(&raw).map(Opened::Structure),
            Some(_) => bio::read_newick(&String::from_utf8_lossy(&raw)).map(Opened::Tree),
            None => Err(tr("Not a recognised bioinformatics file")),
        };
        match r {
            Ok(o) => {
                if let Opened::Structure(s) = &o {
                    self.structure = Some(s.clone());
                    self.tab = 2;
                }
                if let Opened::Tree(t) = &o {
                    self.tree = Some(t.clone());
                    self.tab = 3;
                }
                self.summary = cram_summary.or_else(|| bio::summarize(path, &data).ok());
                self.opened = o;
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn align(&mut self) {
        let mut t = algo::Tracer::new(1);
        let a = balgo::nw(&self.a, &self.b, 1.0, -1.0, -1.0, None, &mut t);
        let (n, m) = (self.a.len(), self.b.len());
        let mut dp = vec![vec![0.0; m + 1]; n + 1];
        for (i, row) in dp.iter_mut().enumerate() {
            for (j, c) in row.iter_mut().enumerate() {
                *c = balgo::nw(&self.a[..i], &self.b[..j], 1.0, -1.0, -1.0, None, &mut algo::Tracer::quiet()).score;
            }
        }
        self.dp = dp;
        self.aln = Some(a);
    }

    /// Run a bio algorithm and keep it as a recording (one frame per traced step, with the
    /// operation counters), so every run can be replayed here and in Recordings.
    fn run_algo(&mut self, k: usize, inp: &algo::Input) {
        let es = balgo::entries();
        let Some(e) = es.get(k) else { return };
        let run = algo::run(e, inp, 400);
        record_run(&run, &e.name);
        self.algo_pick = k;
        self.replay = None;
        self.algo_out = Some(run);
    }

    fn run_esm(&mut self) -> Result<String, String> {
        let m = modeldive_engine::bio_esm::Esm::open(std::path::Path::new(&self.esm_path))?;
        let o = m.forward(&m.encode(&self.esm_seq));
        let c = m.contacts(&o);
        // Attention each residue receives in the last layer (mean over heads), without <cls>/<eos>.
        if let Some(last) = o.attn.last() {
            let t = o.tokens.len();
            let mut a = vec![0f32; t.saturating_sub(2)];
            for h in last {
                for row in h.iter() {
                    for (j, v) in row.iter().enumerate().take(t.saturating_sub(1)).skip(1) {
                        a[j - 1] += v / last.len() as f32;
                    }
                }
            }
            let mx = a.iter().cloned().fold(1e-9, f32::max);
            self.esm_attn = a.iter().map(|v| v / mx).collect();
        }
        let scan = m.mutation_scan(&self.esm_seq);
        self.esm = Some((c, scan));
        Ok(trf("Ran the protein model on {} residues", &[&self.esm_seq.len()]))
    }

    /// The opened h5ad's cells as a CSV for Datasets 3-D (cell, label, cluster, PC1…PC10), saved
    /// under `<settings>/bio/`, and the jump there with its `open` action.
    pub fn hand_off(&self) -> Result<crate::workspace::Target, String> {
        let Opened::Cells(c) = &self.opened else { return Err(tr("Open an h5ad file first")) };
        let k = c.pcs.first().map(|r| r.len()).unwrap_or(0).min(10);
        let mut csv = String::from("cell,label,cluster");
        for j in 0..k {
            csv += &format!(",pc{}", j + 1);
        }
        csv.push('\n');
        for (i, r) in c.pcs.iter().enumerate() {
            let lab = c.labels.as_ref().map(|l| l.1.get(l.2[i]).cloned().unwrap_or_default()).unwrap_or_else(|| format!("cluster {}", c.clusters[i]));
            csv += &format!("cell{i},\"{}\",{}", lab.replace('"', "'"), c.clusters[i]);
            for v in r.iter().take(k) {
                csv += &format!(",{v:.5}");
            }
            csv.push('\n');
        }
        let dir = crate::settings::dir().join("bio");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let stem = std::path::Path::new(&self.path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "cells".into());
        let out = dir.join(format!("{stem}_cells.csv"));
        std::fs::write(&out, csv).map_err(|e| e.to_string())?;
        let p = out.to_string_lossy().into_owned();
        Ok(crate::workspace::Target { view: "Datasets 3-D".into(), dataset: Some(p.clone()), action: Some(("open".into(), obj! { "path" => p.as_str(), "method" => "umap" })), ..Default::default() })
    }

    fn structure_or_demo(&self) -> Structure {
        self.structure.clone().unwrap_or_else(demo_structure)
    }
}

/// Record an algorithm run (source `bio`): one frame per traced step.
/// Files above this size are opened through their index (BAI / tabix) instead of read whole.
pub const BIG_FILE: u64 = 64 << 20;

/// The format a file can be opened by index as: BAM, CRAM, or bgzip VCF / GFF / GTF / BED.
pub fn indexed_kind(path: &str) -> Option<&'static str> {
    let p = path.to_ascii_lowercase();
    Some(if p.ends_with(".bam") {
        "bam"
    } else if p.ends_with(".cram") {
        "cram"
    } else if p.ends_with(".vcf.gz") || p.ends_with(".vcf.bgz") {
        "vcf"
    } else if p.ends_with(".gff.gz") || p.ends_with(".gff3.gz") || p.ends_with(".gtf.gz") {
        "gff"
    } else if p.ends_with(".bed.gz") {
        "bed"
    } else {
        return None;
    })
}

pub fn record_run(run: &algo::Run, name: &str) {
    let n = run.steps.len().max(1);
    for (k, st) in run.steps.iter().enumerate() {
        let c = st.at;
        crate::recordings::push("bio", &format!("{name} ({})", run.id), "", k, (k + 1) as f32 / n as f32, &st.note, &[("comparisons", c.cmp as f64), ("operations", c.total() as f64), ("writes", c.write as f64)]);
    }
    if run.steps.is_empty() {
        crate::recordings::push("bio", name, "", 0, 1.0, "no steps", &[("operations", run.counters.total() as f64)]);
    }
    crate::recordings::finish("bio");
}

/// A synthetic helix–turn–helix C-alpha trace (no download needed for the viewer to show).
pub fn demo_structure() -> Structure {
    let seq = "MKTAYIAKQRQISFVKSHFSRQ";
    let mut s = Structure { title: "synthetic helix-turn-helix".into(), ..Default::default() };
    for (i, c) in seq.chars().enumerate() {
        let (x, y, z) = if i < 11 {
            let t = (100.0 * i as f64).to_radians();
            (2.3 * t.cos(), 2.3 * t.sin(), 1.5 * i as f64)
        } else {
            let t = (100.0 * (i - 11) as f64).to_radians();
            (10.0 + 2.3 * t.cos(), 2.3 * t.sin(), 15.0 - 1.5 * (i - 11) as f64)
        };
        s.atoms.push(bio::Atom { serial: i as u32 + 1, name: "CA".into(), res_name: one_to_three(c).into(), chain: "A".into(), res_seq: i as i32 + 1, xyz: [x, y, z], b: 20.0, element: "C".into(), hetero: false });
    }
    s
}

fn one_to_three(c: char) -> &'static str {
    const T: &str = "ALA:A ARG:R ASN:N ASP:D CYS:C GLN:Q GLU:E GLY:G HIS:H ILE:I LEU:L LYS:K MET:M PHE:F PRO:P SER:S THR:T TRP:W TYR:Y VAL:V";
    T.split(' ').find(|p| p.ends_with(c)).map(|p| &p[..3]).unwrap_or("UNK")
}

fn heat(t: &modeldive_ui::Theme, v: f32) -> Color {
    t.surface.mix(t.series_strong, v.clamp(0.0, 1.0))
}

fn draw_matrix(ui: &mut Ui, r: Rect, m: &[Vec<f32>], hi: &[(usize, usize)]) {
    let t = ui.theme.clone();
    let n = m.len();
    if n == 0 {
        return;
    }
    let c = m[0].len();
    let s = (r.w / c as f32).min(r.h / n as f32);
    let (lo, hi_v) = m.iter().flatten().fold((f32::INFINITY, f32::NEG_INFINITY), |a, &x| (a.0.min(x), a.1.max(x)));
    let span = (hi_v - lo).max(1e-6);
    for (i, row) in m.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            let cell = Rect::new(r.x + j as f32 * s, r.y + i as f32 * s, s - 0.5, s - 0.5);
            ui.canvas.fill_rect(cell, heat(&t, (v - lo) / span));
        }
    }
    for &(i, j) in hi {
        ui.canvas.stroke_round_rect(Rect::new(r.x + j as f32 * s, r.y + i as f32 * s, s, s), 1.0, 1.5, t.critical);
    }
    ui.canvas.stroke_round_rect(Rect::new(r.x, r.y, c as f32 * s, n as f32 * s), 0.0, 1.0, t.border);
}

fn project(p: [f64; 3], c: [f64; 3], ang: f32, pitch: f32) -> (f32, f32, f32) {
    let (x, y, z) = ((p[0] - c[0]) as f32, (p[1] - c[1]) as f32, (p[2] - c[2]) as f32);
    let (ca, sa) = (ang.cos(), ang.sin());
    let (x2, z2) = (x * ca + z * sa, -x * sa + z * ca);
    let (cb, sb) = (pitch.cos(), pitch.sin());
    let (y2, z3) = (y * cb - z2 * sb, y * sb + z2 * cb);
    (x2, y2, z3)
}

/// Draw the C-alpha trace; returns each residue's screen point (for picking).
fn draw_structure(ui: &mut Ui, r: Rect, s: &Structure, view: (f32, f32, f32), pick: Option<usize>, contacts: &[(usize, usize, f64)]) -> Vec<(f32, f32)> {
    let t = ui.theme.clone();
    let (ang, pitch, zoom) = view;
    let ca = s.ca();
    if ca.is_empty() {
        return vec![];
    }
    let n = ca.len() as f64;
    let c = [0, 1, 2].map(|k| ca.iter().map(|a| a.3[k]).sum::<f64>() / n);
    let pts: Vec<(f32, f32, f32)> = ca.iter().map(|a| project(a.3, c, ang, pitch)).collect();
    let ext = pts.iter().map(|p| p.0.abs().max(p.1.abs())).fold(1.0f32, f32::max);
    let sc = 0.45 * zoom * r.w.min(r.h) / ext;
    ui.canvas.push_clip(r);
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    let xy = |p: &(f32, f32, f32)| (cx + p.0 * sc, cy - p.1 * sc);
    for &(i, j, _) in contacts {
        let (a, b) = (xy(&pts[i]), xy(&pts[j]));
        ui.canvas.line(a.0, a.1, b.0, b.1, 1.0, t.warning.with_alpha(0.55));
    }
    for k in 1..pts.len() {
        let (a, b) = (xy(&pts[k - 1]), xy(&pts[k]));
        let col = t.palette[0].mix(t.palette[1], k as f32 / pts.len() as f32);
        ui.canvas.line(a.0, a.1, b.0, b.1, 4.0, col);
    }
    let mut order: Vec<usize> = (0..pts.len()).collect();
    order.sort_by(|&a, &b| pts[a].2.total_cmp(&pts[b].2));
    for i in order {
        let (x, y) = xy(&pts[i]);
        let col = t.palette[0].mix(t.palette[1], i as f32 / pts.len() as f32);
        ui.canvas.fill_circle(x, y, if pick == Some(i) { 8.0 } else { 5.0 }, col);
        if pick == Some(i) {
            ui.canvas.stroke_circle(x, y, 10.0, 2.0, t.ink);
        }
        if i % 5 == 0 || pick == Some(i) {
            let lab = format!("{}{}", bio::three_to_one(ca[i].2), ca[i].1);
            let w = ui.text_width(&lab, 10.5, Font::Regular) + 2.0;
            ui.label(Rect::new(x + 6.0, y - 8.0, w, 16.0), &lab, 10.5, Font::Regular, t.ink2);
        }
    }
    ui.canvas.pop_clip();
    pts.iter().map(xy).collect()
}

fn draw_tree(ui: &mut Ui, r: Rect, tr_: &Tree) {
    let t = ui.theme.clone();
    let d = tr_.depths();
    let maxd = d.iter().cloned().fold(1e-9, f64::max);
    let leaves: Vec<usize> = (0..tr_.nodes.len()).filter(|&i| tr_.children(i).is_empty()).collect();
    let mut y = vec![0.0f32; tr_.nodes.len()];
    let step = r.h / leaves.len().max(1) as f32;
    // Leaves in DFS order, internal nodes at the mean of their children.
    fn order(t: &Tree, i: usize, out: &mut Vec<usize>) {
        let ch = t.children(i);
        if ch.is_empty() {
            out.push(i);
        }
        for c in ch {
            order(t, c, out);
        }
    }
    let mut lv = Vec::new();
    order(tr_, 0, &mut lv);
    for (k, &i) in lv.iter().enumerate() {
        y[i] = r.y + step * (k as f32 + 0.5);
    }
    for i in (0..tr_.nodes.len()).rev() {
        let ch = tr_.children(i);
        if !ch.is_empty() {
            y[i] = ch.iter().map(|&c| y[c]).sum::<f32>() / ch.len() as f32;
        }
    }
    let w = r.w - 120.0;
    let x = |i: usize| r.x + (d[i] / maxd) as f32 * w;
    for i in 0..tr_.nodes.len() {
        if let Some(p) = tr_.nodes[i].2 {
            ui.canvas.line(x(p), y[p], x(p), y[i], 1.5, t.axis);
            ui.canvas.line(x(p), y[i], x(i), y[i], 2.0, t.series);
            ui.label(Rect::new((x(p) + x(i)) / 2.0 - 20.0, y[i] - 16.0, 40.0, 14.0), &format!("{:.2}", tr_.nodes[i].1), 10.0, Font::Regular, t.muted);
        }
        if tr_.children(i).is_empty() {
            let w = ui.text_width(&tr_.nodes[i].0, 12.5, Font::Regular).min(110.0) + 2.0;
            ui.label(Rect::new(x(i) + 6.0, y[i] - 8.0, w, 16.0), &tr_.nodes[i].0, 12.5, Font::Regular, t.ink);
        }
    }
}

/// UMAP of the cells coloured by the file's label column (or the Leiden clusters), with a legend.
fn draw_cells(ui: &mut Ui, r: Rect, c: &Cells) {
    let t = ui.theme.clone();
    let side = (r.h - 30.0).min(r.w * 0.6).max(120.0);
    let head = match (&c.labels, c.ari) {
        (Some((col, _, _)), Some(a)) => trf("{} cells × {} genes · UMAP coloured by {} · Leiden clusters agree with it (ARI {})", &[&c.n, &c.genes, col, &format!("{a:.2}")]),
        _ => trf("{} cells × {} genes · UMAP coloured by Leiden cluster", &[&c.n, &c.genes]),
    };
    ui.label(Rect::new(r.x, r.y, r.w, 18.0), &head, 12.5, Font::Bold, t.ink);
    let plot = Rect::new(r.x, r.y + 26.0, side, side);
    ui.canvas.fill_round_rect(plot, 6.0, t.inset);
    let (mut x0, mut x1, mut y0, mut y1) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
    for p in &c.umap {
        (x0, x1, y0, y1) = (x0.min(p[0]), x1.max(p[0]), y0.min(p[1]), y1.max(p[1]));
    }
    let lab: Vec<usize> = c.labels.as_ref().map(|l| l.2.clone()).unwrap_or_else(|| c.clusters.clone());
    for (k, p) in c.umap.iter().enumerate() {
        let x = plot.x + 10.0 + (p[0] - x0) / (x1 - x0).max(1e-6) * (plot.w - 20.0);
        let y = plot.bottom() - 10.0 - (p[1] - y0) / (y1 - y0).max(1e-6) * (plot.h - 20.0);
        ui.canvas.fill_circle(x, y, 3.5, t.palette[lab.get(k).copied().unwrap_or(0) % t.palette.len()]);
    }
    let names: Vec<String> = match &c.labels {
        Some((_, cats, _)) => cats.clone(),
        None => (0..=c.clusters.iter().max().copied().unwrap_or(0)).map(|k| trf("cluster {}", &[&(k + 1)])).collect(),
    };
    for (k, n) in names.iter().enumerate().take(20) {
        let y = plot.y + k as f32 * 20.0;
        ui.canvas.fill_circle(plot.right() + 20.0, y + 8.0, 5.0, t.palette[k % t.palette.len()]);
        let cnt = lab.iter().filter(|&&l| l == k).count();
        let txt = format!("{n} · {cnt}");
        let w = ui.text_width(&txt, 12.0, Font::Regular).min(r.right() - plot.right() - 32.0) + 2.0;
        ui.label(Rect::new(plot.right() + 32.0, y, w, 18.0), &txt, 12.0, Font::Regular, t.ink2);
    }
}

/// Total-ion chromatogram (click a scan to select it) and the selected spectrum as sticks.
fn draw_spectra(ui: &mut Ui, r: Rect, sp: &[modeldive_core::bio_mzml::Spectrum], sel: usize) -> Option<usize> {
    let t = ui.theme.clone();
    let mut pick = None;
    if sp.is_empty() {
        return None;
    }
    let ch = Rect::new(r.x, r.y + 22.0, r.w, 110.0);
    ui.label(Rect::new(r.x, r.y, r.w, 18.0), &tr("Total ion current per scan (click a scan to see its spectrum)"), 12.0, Font::Bold, t.ink);
    ui.canvas.fill_rect(ch, t.inset);
    let tmax = sp.iter().map(|s| s.tic()).fold(1e-9, f64::max);
    let rmax = sp.iter().map(|s| s.rt).fold(1e-9, f64::max);
    for (k, s) in sp.iter().enumerate() {
        let x = ch.x + 6.0 + (s.rt / rmax) as f32 * (ch.w - 12.0);
        let h = (s.tic() / tmax) as f32 * (ch.h - 8.0);
        let c = if k == sel { t.critical } else if s.ms_level >= 2 { t.palette[3] } else { t.series };
        ui.canvas.line(x, ch.bottom(), x, ch.bottom() - h, if k == sel { 3.0 } else { 2.0 }, c);
        let hit = Rect::new(x - 4.0, ch.y, 8.0, ch.h);
        if ui.clicked(hit) {
            pick = Some(k);
        }
    }
    let s = &sp[sel.min(sp.len() - 1)];
    let y = ch.bottom() + 16.0;
    let info = match s.precursor_mz {
        Some(p) => trf("{} · MS{} · {} s · precursor m/z {} · {} peaks", &[&s.id, &s.ms_level, &format!("{:.1}", s.rt), &format!("{p:.3}"), &s.mz.len()]),
        None => trf("{} · MS{} · {} s · {} peaks", &[&s.id, &s.ms_level, &format!("{:.1}", s.rt), &s.mz.len()]),
    };
    ui.label(Rect::new(r.x, y, r.w, 18.0), &info, 12.0, Font::Bold, t.ink2);
    let pl = Rect::new(r.x, y + 24.0, r.w, (r.bottom() - y - 44.0).max(60.0));
    ui.canvas.line(pl.x, pl.bottom(), pl.right(), pl.bottom(), 1.0, t.axis);
    let (m0, m1) = (s.mz.iter().copied().fold(f64::INFINITY, f64::min), s.mz.iter().copied().fold(0.0, f64::max));
    let imax = s.intensity.iter().copied().fold(1e-9, f64::max);
    let xm = |m: f64| pl.x + ((m - m0) / (m1 - m0).max(1e-9)) as f32 * pl.w;
    for (m, i) in s.mz.iter().zip(&s.intensity) {
        let x = xm(*m);
        ui.canvas.line(x, pl.bottom(), x, pl.bottom() - (*i / imax) as f32 * pl.h, 1.5, t.series);
    }
    if let Some(p) = s.precursor_mz {
        let x = xm(p);
        ui.canvas.fill_triangle([(x - 5.0, pl.y - 2.0), (x + 5.0, pl.y - 2.0), (x, pl.y + 6.0)], t.critical);
    }
    let mut peaks: Vec<(f64, f64)> = s.mz.iter().copied().zip(s.intensity.iter().copied()).collect();
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (m, i) in peaks.iter().take(5) {
        let lab = format!("{m:.2}");
        let w = ui.text_width(&lab, 10.0, Font::Regular) + 2.0;
        ui.label(Rect::new((xm(*m) - w / 2.0).clamp(pl.x, pl.right() - w), pl.bottom() - (*i / imax) as f32 * pl.h - 14.0, w, 12.0), &lab, 10.0, Font::Regular, t.ink2);
    }
    for k in 0..5 {
        let m = m0 + (m1 - m0) * k as f64 / 4.0;
        let lab = format!("{m:.0}");
        let w = ui.text_width(&lab, 10.0, Font::Regular) + 2.0;
        ui.label(Rect::new((xm(m) - w / 2.0).clamp(pl.x, pl.right() - w), pl.bottom() + 2.0, w, 12.0), &lab, 10.0, Font::Regular, t.muted);
    }
    pick
}

/// Draw one traced frame of a bio algorithm (matrix, table, tree, points, series, array, text).
fn draw_frame(ui: &mut Ui, r: Rect, f: &algo::Frame) {
    let t = ui.theme.clone();
    match f {
        algo::Frame::Matrix { m, hi } => {
            let rows: Vec<Vec<f32>> = m.rows().into_iter().map(|r| r.into_iter().map(|x| x.max(-50.0) as f32).collect()).collect();
            let side = r.h.min(r.w).max(40.0);
            draw_matrix(ui, Rect::new(r.x, r.y, side, side), &rows, hi);
        }
        algo::Frame::Table { rows, .. } => {
            for (k, (a, b)) in rows.iter().take(((r.h / 20.0) as usize).max(1)).enumerate() {
                let y = r.y + k as f32 * 20.0;
                ui.label(Rect::new(r.x, y, 90.0, 18.0), a, 12.0, Font::Regular, t.muted);
                ui.label(Rect::new(r.x + 96.0, y, r.w - 96.0, 18.0), b, 13.0, Font::Mono, t.ink);
            }
        }
        algo::Frame::Tree { nodes, .. } => {
            let tree = Tree { nodes: nodes.iter().map(|(l, p)| (l.clone(), 1.0, *p)).collect() };
            draw_tree(ui, Rect::new(r.x, r.y, r.w.min(700.0), r.h.min(360.0)), &tree);
        }
        algo::Frame::Array { v, hi, sel, .. } => {
            draw_bars(ui, Rect::new(r.x, r.y, r.w.min(900.0), r.h.min(200.0)), v, "", t.series);
            let n = v.len().max(1) as f32;
            let w = r.w.min(900.0);
            for &i in hi.iter().chain(sel) {
                let x = r.x + (i as f32 + 0.5) * w / n;
                ui.canvas.line(x, r.y, x, r.y + r.h.min(200.0), 2.0, t.critical);
            }
        }
        algo::Frame::Series { xy, .. } => {
            let v: Vec<f64> = xy.iter().map(|p| p[1]).collect();
            draw_bars(ui, Rect::new(r.x, r.y, r.w.min(900.0), r.h.min(200.0)), &v, "", t.series);
        }
        algo::Frame::Text { text, pat, at, .. } => {
            let s0 = at.saturating_sub(20);
            let seg: String = text.chars().skip(s0).take(80).collect();
            ui.label(Rect::new(r.x, r.y, r.w, 18.0), &seg, 13.0, Font::Mono, t.ink);
            let cw = ui.text_width("M", 13.0, Font::Mono);
            ui.label(Rect::new(r.x + (at - s0) as f32 * cw, r.y + 20.0, r.w, 18.0), pat, 13.0, Font::Mono, t.series);
        }
        algo::Frame::Points { pts, label, .. } => {
            let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for p in pts {
                (x0, x1, y0, y1) = (x0.min(p[0]), x1.max(p[0]), y0.min(p[1]), y1.max(p[1]));
            }
            let side = r.h.min(r.w).min(360.0);
            for (k, p) in pts.iter().enumerate() {
                let x = r.x + ((p[0] - x0) / (x1 - x0).max(1e-9)) as f32 * side;
                let y = r.y + side - ((p[1] - y0) / (y1 - y0).max(1e-9)) as f32 * side;
                let c = t.palette[label.get(k).map(|&l| l as usize).unwrap_or(0) % t.palette.len()];
                ui.canvas.fill_circle(x, y, 3.5, c);
            }
        }
        _ => {}
    }
}

fn draw_bars(ui: &mut Ui, r: Rect, v: &[f64], title: &str, color: Color) {
    let t = ui.theme.clone();
    ui.label(Rect::new(r.x, r.y, r.w, 18.0), title, 12.0, Font::Bold, t.ink);
    let r = Rect::new(r.x, r.y + 22.0, r.w, r.h - 22.0);
    ui.canvas.fill_rect(r, t.inset);
    let mx = v.iter().cloned().fold(1e-9, f64::max);
    let bw = r.w / v.len().max(1) as f32;
    for (i, &x) in v.iter().enumerate() {
        let h = (x / mx) as f32 * (r.h - 4.0);
        ui.canvas.fill_rect(Rect::new(r.x + i as f32 * bw, r.bottom() - h, (bw - 1.0).max(1.0), h), color);
    }
}

impl View for Bio {
    fn name(&self) -> &'static str {
        mark("Bioinformatics")
    }
    fn group(&self) -> &'static str {
        mark("Data")
    }
    fn hint(&self) -> &'static str {
        mark("Sequences, reads, alignments, variants, genome tracks, protein structures and trees; bio algorithms step by step; protein language models")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.open(path);
    }

    fn draw(&mut self, ui: &mut Ui, _ctx: &mut Ctx, r: Rect) {
        if self.path.is_empty() && self.summary.is_none() && self.error.is_none() {
            if let Ok(rf) = std::env::var("MODELDIVE_BIO_REF") {
                self.open(&rf);
            }
            if let Ok(f) = std::env::var("MODELDIVE_BIO_FILE") {
                let tab = self.tab;
                self.open(&f);
                if let Ok(loc) = std::env::var("MODELDIVE_BIO_LOCUS") {
                    let _ = self.genome.go(&loc);
                    self.genome.refresh();
                }
                if std::env::var("MODELDIVE_BIO_TAB").is_ok() {
                    self.tab = tab;
                }
            }
        }
        if self.esm.is_none() && !self.esm_path.is_empty() && self.error.is_none() && std::env::var("MODELDIVE_BIO_ESM").is_ok() {
            if let Some(s) = &self.structure {
                let seq = s.sequence();
                if !seq.is_empty() {
                    self.esm_seq = seq;
                }
            }
            if let Err(e) = self.run_esm() {
                self.error = Some(e);
            }
        }
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Bioinformatics"), &tr("Open FASTA, FASTQ, SAM/BAM/CRAM, VCF/BCF, GFF/GTF, BED, PDB/mmCIF, Newick, h5ad or mzML files; everything runs on this computer"));
        let (bar, body) = body.take_top(44.0);
        if let Some(k) = segmented(ui, ui.at(bar, 0.0, bar.w.min(860.0), bar.y, 32.0), &TABS, self.tab) {
            self.tab = k;
        }
        let body = body.inset(4.0);
        if let Some(e) = &self.error {
            ui.label(Rect::new(body.x, body.y, body.w, 20.0), &format!("⚠ {e}"), 12.5, Font::Regular, t.critical);
        }
        let body = Rect::new(body.x, body.y + 24.0, body.w, body.h - 24.0);
        match self.tab {
            0 => {
                let ol = tr("Open a file…");
                let bw = ui.button_width(&ol);
                if ui.button(ui.at(body, 0.0, bw, body.y, 32.0), &ol, ButtonKind::Primary) {
                    self.choosing = true;
                }
                if matches!(self.opened, Opened::Cells(_)) {
                    let l = tr("Open in Datasets 3-D");
                    let w = ui.button_width(&l);
                    if ui.button(ui.at(body, bw + 10.0, w, body.y, 32.0), &l, ButtonKind::Normal) {
                        match self.hand_off() {
                            Ok(t) => _ctx.go = Some(t),
                            Err(e) => self.error = Some(e),
                        }
                    }
                }
                let mut y = body.y + 44.0;
                if let Some(s) = &self.summary {
                    let items: Vec<(String, String)> = s.as_object().map(|o| o.iter().filter(|(_, v)| !matches!(v, Json::Array(_) | Json::Object(_))).map(|(k, v)| (k.clone(), v.to_compact().trim_matches('"').chars().take(80).collect())).collect()).unwrap_or_default();
                    ui.label(Rect::new(body.x, y, body.w, 18.0), &self.path, 12.0, Font::Regular, t.muted);
                    y += 22.0;
                    y += super::pairs(ui, ui.at(body, 0.0, body.w.min(560.0), y, 200.0), &items) + 12.0;
                }
                let (w2, h2) = ((body.w - 20.0) / 2.0, 150.0);
                match &mut self.opened {
                    Opened::Seqs(q, fq) => {
                        if *fq {
                            draw_bars(ui, Rect::new(body.x, y, w2, h2), &q.per_base_q, &tr("Mean quality per base"), t.series);
                        }
                        draw_bars(ui, Rect::new(body.x + if *fq { w2 + 20.0 } else { 0.0 }, y, w2, h2), &q.gc_hist.iter().map(|&x| x as f64).collect::<Vec<_>>(), &tr("GC content per read (%)"), t.palette[2]);
                        let kms = q.top_kmers.iter().take(6).map(|(k, c)| format!("{k} ×{c}")).collect::<Vec<_>>().join("   ");
                        ui.label(Rect::new(body.x, y + h2 + 12.0, body.w, 18.0), &trf("Over-represented 8-mers near read ends (adapter candidates): {}", &[&kms]), 12.0, Font::Regular, t.ink2);
                    }
                    Opened::Sam(s) => {
                        if let Some((name, len)) = s.refs.first() {
                            let cov = bio::coverage(s, name, (*len as usize).min(100_000));
                            draw_bars(ui, Rect::new(body.x, y, body.w, h2), &cov.iter().map(|&x| x as f64).collect::<Vec<_>>(), &trf("Coverage over {}", &[name]), t.series);
                            let lane = Rect::new(body.x, y + h2 + 14.0, body.w, body.bottom() - y - h2 - 14.0);
                            let sx = lane.w / (*len).max(1) as f32;
                            for (k, rec) in s.recs.iter().filter(|r| r.flag & 4 == 0).take(60).enumerate() {
                                let x0 = lane.x + (rec.pos.saturating_sub(1)) as f32 * sx;
                                let w = bio::ref_span(&rec.cigar) as f32 * sx;
                                ui.canvas.fill_round_rect(Rect::new(x0, lane.y + (k % 12) as f32 * 12.0, w.max(2.0), 9.0), 2.0, if rec.flag & 16 != 0 { t.palette[3] } else { t.palette[0] });
                            }
                        }
                    }
                    Opened::Features(fs) => {
                        let maxe = fs.iter().map(|f| f.end).max().unwrap_or(1) as f32;
                        let lane = Rect::new(body.x, y, body.w, 200.0);
                        ui.canvas.line(lane.x, lane.y + 4.0, lane.right(), lane.y + 4.0, 1.0, t.axis);
                        for (k, f) in fs.iter().take(200).enumerate() {
                            let x0 = lane.x + f.start as f32 / maxe * lane.w;
                            let w = ((f.end - f.start + 1) as f32 / maxe * lane.w).max(2.0);
                            let yy = lane.y + 14.0 + (k % 8) as f32 * 22.0;
                            ui.canvas.fill_round_rect(Rect::new(x0, yy, w, 12.0), 3.0, t.palette[k % 8]);
                            let nm = f.attr("Name").or(f.attr("ID")).or(f.attr("gene_id")).unwrap_or(&f.kind);
                            ui.label(Rect::new(x0, yy + 12.0, 160.0, 12.0), &format!("{nm} {}", f.strand), 10.0, Font::Regular, t.ink2);
                        }
                    }
                    Opened::Vcf(vs) => {
                        let maxp = vs.iter().map(|v| v.pos).max().unwrap_or(1) as f32;
                        let lane = Rect::new(body.x, y + 20.0, body.w, 60.0);
                        ui.canvas.line(lane.x, lane.y + 30.0, lane.right(), lane.y + 30.0, 1.0, t.axis);
                        for v in vs.iter().take(2000) {
                            let x = lane.x + v.pos as f32 / maxp * lane.w;
                            let c = match v.kind() {
                                "SNV" => t.palette[0],
                                "insertion" => t.good,
                                "deletion" => t.critical,
                                _ => t.muted,
                            };
                            ui.canvas.line(x, lane.y + 10.0, x, lane.y + 30.0, 2.0, c);
                            ui.canvas.fill_circle(x, lane.y + 8.0, 4.0, c);
                        }
                    }
                    Opened::Cells(c) => draw_cells(ui, Rect::new(body.x, y, body.w, body.bottom() - y), c),
                    Opened::Spectra(sp, sel) => {
                        if let Some(k) = draw_spectra(ui, Rect::new(body.x, y, body.w, body.bottom() - y), sp, *sel) {
                            *sel = k;
                        }
                    }
                    _ => {
                        if self.summary.is_none() {
                            super::empty(ui, Rect::new(body.x, y, body.w, 200.0), &tr("No file open"), &tr("Open a sequence, alignment, variant, feature, structure or tree file to see it here."));
                        }
                    }
                }
            }
            1 => {
                let w = (body.w - 120.0) / 2.0;
                ui.text_field(id("bio-a"), Rect::new(body.x, body.y, w, 32.0), &mut self.a, "A");
                ui.text_field(id("bio-b"), Rect::new(body.x + w + 10.0, body.y, w, 32.0), &mut self.b, "B");
                let al = tr("Align");
                if ui.button(Rect::new(body.right() - 100.0, body.y, 100.0, 32.0), &al, ButtonKind::Primary) || self.aln.is_none() {
                    self.a.truncate(200);
                    self.b.truncate(200);
                    self.align();
                }
                if let Some(a) = &self.aln {
                    let y = body.y + 46.0;
                    ui.label(Rect::new(body.x, y, body.w, 18.0), &trf("Needleman–Wunsch score {} (match 1, mismatch −1, gap −1)", &[&a.score]), 12.5, Font::Bold, t.ink);
                    let mid: String = a.a.chars().zip(a.b.chars()).map(|(x, y)| if x == y { '|' } else if x == '-' || y == '-' { ' ' } else { '·' }).collect();
                    // Columns laid out left to right (sequences read that way in every language);
                    // dragging across them brushes a column range, linked to the DP path below.
                    let cw = ui.text_width("M", 14.0, Font::Mono).max(6.0);
                    let ncol = a.a.chars().count();
                    let strip = Rect::new(body.x, y + 24.0, cw * ncol as f32, 54.0);
                    let (mx, _) = ui.input.mouse;
                    let col_at = |x: f32| (((x - strip.x) / cw).floor().max(0.0) as usize).min(ncol.saturating_sub(1));
                    if ui.input.pressed && ui.hover(strip) {
                        self.brush_anchor = Some(col_at(mx));
                        self.brush = Some((col_at(mx), col_at(mx)));
                    }
                    if let Some(k0) = self.brush_anchor {
                        let k1 = col_at(mx);
                        self.brush = Some((k0.min(k1), k0.max(k1)));
                        if ui.input.released || !ui.input.down {
                            self.brush_anchor = None;
                        }
                    }
                    if let Some((c0, c1)) = self.brush {
                        ui.canvas.fill_round_rect(Rect::new(strip.x + c0 as f32 * cw, strip.y - 2.0, (c1 - c0 + 1) as f32 * cw, strip.h + 4.0), 3.0, t.wash);
                    }
                    for (k, line) in [&a.a, &mid, &a.b].iter().enumerate() {
                        for (c, ch) in line.chars().enumerate() {
                            let col = if k == 1 { t.muted } else if ch == '-' { t.critical } else { t.ink };
                            ui.label(Rect::new(strip.x + c as f32 * cw, strip.y + k as f32 * 18.0, cw + 1.0, 18.0), &ch.to_string(), 14.0, Font::Mono, col);
                        }
                    }
                    // Path cells for the brushed columns (path runs (0,0) → (n,m); column k ends at cell k+1).
                    let path = &a.path;
                    let hi: Vec<(usize, usize)> = match self.brush {
                        Some((c0, c1)) => path.iter().skip(1).enumerate().filter(|(k, _)| *k >= c0 && *k <= c1).map(|(_, p)| *p).collect(),
                        None => a.path.clone(),
                    };
                    let note = match self.brush {
                        Some((c0, c1)) => {
                            let idn = a.a.chars().zip(a.b.chars()).skip(c0).take(c1 - c0 + 1).filter(|(x, y)| x == y && *x != '-').count();
                            trf("Columns {}–{} brushed: {} identical", &[&(c0 + 1), &(c1 + 1), &idn])
                        }
                        None => tr("Drag across the alignment to brush columns; their DP cells light up"),
                    };
                    ui.label(Rect::new(body.x, y + 82.0, body.w, 18.0), &note, 12.0, Font::Regular, t.ink2);
                    let dp: Vec<Vec<f32>> = self.dp.iter().map(|r| r.iter().map(|&x| x as f32).collect()).collect();
                    let top = y + 106.0;
                    let side = (body.bottom() - top).min(body.w).max(60.0);
                    draw_matrix(ui, Rect::new(body.x, top, side, side), &dp, &hi);
                }
            }
            2 => {
                let s = self.structure_or_demo();
                let (left, right) = ui.lead(body, body.w * 0.58);
                let right = right.pad(10.0, 0.0, 10.0, 0.0);
                let rot = tr("Rotate");
                let bw = ui.button_width(&rot);
                if ui.button(ui.at(left, 0.0, bw, left.y, 30.0), &rot, ButtonKind::Normal) {
                    self.angle += 0.5;
                    if !self.flat {
                        let _ = self.stage.op(&obj! { "op" => "orbit", "yaw" => self.angle as f64, "pitch" => self.pitch as f64 });
                    }
                }
                let rs = tr("Reset view");
                let bw2 = ui.button_width(&rs);
                if ui.button(ui.at(left, bw + 8.0, bw2, left.y, 30.0), &rs, ButtonKind::Ghost) {
                    (self.angle, self.pitch, self.zoom, self.pick) = (0.6, 0.35, 1.0, None);
                    let _ = self.stage.op(&obj! { "op" => "back" });
                    let _ = self.stage.op(&obj! { "op" => "reset" });
                }
                let ldx = bw + bw2 + 20.0;
                ui.label(ui.at(left, ldx, (left.w - ldx).max(0.0), left.y + 6.0, 18.0), &trf("{} · {} residues · contacts under 8 Å", &[&s.title, &s.ca().len()]), 12.0, Font::Regular, t.muted);
                let contacts = s.contacts(8.0, 4);
                let area = Rect::new(left.x, left.y + 36.0, left.w, left.h - 58.0);
                // Representation toggles (3-D) and the 2-D fallback switch, in a row under the title.
                let opts = [mark("Ribbon"), mark("Sticks"), mark("Surface"), mark("Contacts"), mark("Attention"), mark("Mutations")];
                let mut dx = 0.0f32;
                let oy = left.y + 36.0;
                let mut ctl = Vec::new();
                let flat_l = if self.flat { tr("3-D") } else { tr("2-D") };
                let w = ui.button_width(&flat_l);
                let fr = ui.at(left, dx, w, oy, 26.0);
                if ui.button(fr, &flat_l, ButtonKind::Ghost) {
                    self.flat = !self.flat;
                }
                ctl.push(fr);
                dx += w + 6.0;
                if !self.flat {
                    for (k, o) in opts.iter().enumerate() {
                        let l = tr(o);
                        let w = ui.button_width(&l);
                        if dx + w > left.w {
                            break;
                        }
                        let rr = ui.at(left, dx, w, oy, 26.0);
                        if ui.button(rr, &l, if self.mol.get(k) { ButtonKind::Primary } else { ButtonKind::Ghost }) {
                            let v = !self.mol.get(k);
                            self.mol.set(k, v);
                        }
                        ctl.push(rr);
                        dx += w + 6.0;
                    }
                    let wi = tr("Walk inside");
                    let w = ui.button_width(&wi);
                    if dx + w <= left.w {
                        let rr = ui.at(left, dx, w, oy, 26.0);
                        if ui.button(rr, &wi, ButtonKind::Ghost) {
                            let c = super::bio_mol3d::CENTRE;
                            let _ = self.stage.op(&obj! { "op" => "walk", "x" => c[0] as f64, "y" => c[1] as f64, "z" => c[2] as f64 + 0.05 });
                        }
                        ctl.push(rr);
                    }
                    let stage_area = Rect::new(left.x, oy + 32.0, left.w, left.bottom() - 22.0 - oy - 32.0);
                    if let Some(sc) = self.structure_scene() {
                        let key = format!("{}|{}|{:?}|{}|{}", self.path, self.mol.key(), self.pick, self.esm_attn.len(), self.esm.is_some());
                        self.stage.set(key, sc, ui.input.time);
                    }
                    let nav_rects = self.stage.draw_controls_rects(stage_area);
                    ctl.extend(nav_rects.iter().copied());
                    let (mx, my) = ui.input.mouse;
                    let on_ctl = ctl.iter().any(|c| c.contains(mx, my));
                    if ui.input.pressed && ui.hover(stage_area) && !on_ctl {
                        self.stage_down = Some((mx, my));
                    }
                    self.stage.draw(ui, _ctx, stage_area, &ctl, false);
                    self.stage.draw_controls(ui, stage_area);
                    if ui.input.released {
                        if let Some((px, py)) = self.stage_down.take() {
                            if (mx - px).abs() + (my - py).abs() < 6.0 && ui.hover(stage_area) && !on_ctl {
                                if let Some(hid) = self.stage.s3.hovered() {
                                    let tok = self
                                        .stage
                                        .s3
                                        .scene
                                        .as_ref()
                                        .and_then(|sc| sc.nodes.iter().find(|n| n.id == hid))
                                        .and_then(|n| n.pick.token)
                                        .or_else(|| hid.strip_prefix("ca").and_then(|v| v.parse::<usize>().ok()));
                                    if let Some(h) = tok {
                                        self.pick = Some(h);
                                    }
                                }
                            }
                        }
                    }
                }
                let area = Rect::new(area.x, area.y + 32.0, area.w, area.h - 32.0);
                // 2-D fallback: drag rotates (yaw / tilt), wheel or pinch zooms, a click picks.
                let (mx, my) = ui.input.mouse;
                let area = if self.flat { area } else { Rect::new(area.x, area.y, 0.0, 0.0) };
                if ui.input.pressed && ui.hover(area) {
                    self.drag = Some((mx, my));
                    self.brush_anchor = None;
                }
                let mut moved = false;
                if let Some((px, py)) = self.drag {
                    if ui.input.down || ui.input.released {
                        let (dx, dy) = (mx - px, my - py);
                        if dx.abs() + dy.abs() > 0.5 {
                            self.angle += dx * 0.01;
                            self.pitch = (self.pitch + dy * 0.01).clamp(-1.5, 1.5);
                            moved = true;
                        }
                        self.drag = Some((mx, my));
                    }
                }
                if ui.hover(area) {
                    let z = ui.input.scroll.1 * 0.01 + ui.input.zoom;
                    if z != 0.0 {
                        self.zoom = (self.zoom * (1.0 + z)).clamp(0.3, 6.0);
                    }
                }
                let pts = if self.flat { draw_structure(ui, area, &s, (self.angle, self.pitch, self.zoom), self.pick, &contacts) } else { Vec::new() };
                if ui.input.released && self.drag.is_some() {
                    self.drag = None;
                    if !moved && ui.hover(area) {
                        self.pick = pts.iter().enumerate().map(|(i, p)| (i, (p.0 - mx).powi(2) + (p.1 - my).powi(2))).filter(|x| x.1 < 400.0).min_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0);
                    }
                }
                let caa = s.ca();
                let info = match self.pick.and_then(|i| caa.get(i).map(|a| (i, a))) {
                    Some((i, a)) => {
                        let nb = contacts.iter().filter(|c| c.0 == i || c.1 == i).count();
                        trf("Picked {} {} (chain {}) · {} contacts", &[&a.2, &a.1, &a.0, &nb])
                    }
                    None => tr("Drag to rotate · scroll or pinch to zoom · click a residue to pick it"),
                };
                ui.label(Rect::new(left.x, left.bottom() - 20.0, left.w, 18.0), &info, 12.0, Font::Regular, t.ink2);
                let l = s.ca().len();
                let mut m = vec![vec![0.0f32; l]; l];
                for &(i, j, d) in &contacts {
                    m[i][j] = (8.0 - d as f32) / 8.0;
                    m[j][i] = m[i][j];
                }
                if let Some((c, _)) = &self.esm {
                    if c.len() == l {
                        for i in 0..l {
                            for j in 0..i {
                                m[i][j] = c[i][j];
                            }
                        }
                    }
                }
                ui.label(Rect::new(right.x, right.y, right.w, 18.0), &tr("Contact map (upper: structure, lower: protein model)"), 12.0, Font::Bold, t.ink);
                let side = right.w.min(right.h - 30.0);
                let hi: Vec<(usize, usize)> = self.pick.filter(|&p| p < l).map(|p| (0..l).map(|j| (p, j)).collect()).unwrap_or_default();
                draw_matrix(ui, ui.at(right, 0.0, side, right.y + 24.0, side), &m, &hi);
            }
            3 => {
                if self.tree.is_none() {
                    let (n, d) = (["a", "b", "c", "d", "e"].map(String::from).to_vec(), vec![vec![0.0, 5.0, 9.0, 9.0, 8.0], vec![5.0, 0.0, 10.0, 10.0, 9.0], vec![9.0, 10.0, 0.0, 8.0, 7.0], vec![9.0, 10.0, 8.0, 0.0, 3.0], vec![8.0, 9.0, 7.0, 3.0, 0.0]]);
                    self.tree = Some(balgo::nj(&n, &d, &mut algo::Tracer::quiet()));
                }
                if let Some(tr_) = &self.tree {
                    ui.label(Rect::new(body.x, body.y, body.w, 18.0), &tr_.to_newick(), 12.0, Font::Mono, t.muted);
                    draw_tree(ui, Rect::new(body.x, body.y + 30.0, body.w, (body.h - 30.0).min(520.0)), tr_);
                }
            }
            4 => {
                let es = balgo::entries();
                let (list, out) = ui.lead(body, 300.0);
                let out = out.pad(10.0, 0.0, 10.0, 0.0);
                for (k, e) in es.iter().enumerate() {
                    let rr = Rect::new(list.x, list.y + k as f32 * 23.0, list.w - 10.0, 21.0);
                    if k == self.algo_pick {
                        ui.canvas.fill_round_rect(rr, 4.0, t.wash);
                    }
                    if ui.clicked(rr) {
                        self.algo_pick = k;
                        self.algo_out = None;
                    }
                    ui.label(rr.pad(8.0, 3.0, 0.0, 0.0), &crate::lang::tr_dyn(&e.name), 12.0, if k == self.algo_pick { Font::Bold } else { Font::Regular }, t.ink);
                }
                if self.algo_out.is_none() && self.algo_pick < es.len() {
                    self.run_algo(self.algo_pick, &algo::Input::default());
                }
                if let (Some(e), Some(run)) = (es.get(self.algo_pick), &self.algo_out) {
                    let mut y = out.y;
                    ui.label(Rect::new(out.x, y, out.w, 20.0), &format!("{} · {}", crate::lang::tr_dyn(&e.name), crate::lang::tr_dyn(&e.problem)), 15.0, Font::Bold, t.ink);
                    y += 24.0;
                    // The beginner description is translated; the "how" sentence stays English data.
                    let about = if crate::lang::code() == "en" { format!("{} {}", e.about[0], e.about[1]) } else { crate::lang::tr_dyn(&e.about[0]) };
                    y += ui.paragraph(Rect::new(out.x, y, out.w.min(720.0), 40.0), &about, 12.5, Font::Regular, t.ink2) + 8.0;
                    ui.label(Rect::new(out.x, y, out.w, 18.0), &trf("{} steps traced · {} operations · {} ms", &[&run.steps.len(), &run.counters.total(), &format!("{:.2}", run.ms)]), 12.0, Font::Regular, t.muted);
                    y += 22.0;
                    let res = match &run.out {
                        Ok(j) => j.to_compact(),
                        Err(e) => e.clone(),
                    };
                    y += ui.paragraph(Rect::new(out.x, y, out.w.min(720.0), 40.0), &res.chars().take(600).collect::<String>(), 12.0, Font::Mono, t.ink) + 10.0;
                    // Replay: step through the recorded trace.
                    let ns = run.steps.len();
                    let cur = self.replay.unwrap_or(ns.saturating_sub(1)).min(ns.saturating_sub(1));
                    if ns > 1 {
                        let mut x = out.x;
                        for (lab, d) in [("⏮", -(ns as i64)), ("◀", -1i64), ("▶", 1), ("⏭", ns as i64)] {
                            if ui.button(Rect::new(x, y, 34.0, 26.0), lab, ButtonKind::Normal) {
                                self.replay = Some((cur as i64 + d).clamp(0, ns as i64 - 1) as usize);
                            }
                            x += 38.0;
                        }
                        ui.label(Rect::new(x + 6.0, y + 4.0, 260.0, 18.0), &trf("Replay step {} of {}", &[&(cur + 1), &ns]), 12.0, Font::Regular, t.muted);
                        y += 32.0;
                    }
                    if let Some(st) = run.steps.get(cur) {
                        ui.label(Rect::new(out.x, y, out.w, 18.0), &st.note, 12.0, Font::Bold, t.ink2);
                        y += 22.0;
                        draw_frame(ui, Rect::new(out.x, y, out.w, out.bottom() - y), &st.frame);
                    }
                }
            }
            6 => self.genome.draw(ui, body),
            _ => {
                let w = body.w - 130.0;
                ui.text_field(id("bio-esm-path"), Rect::new(body.x, body.y, w * 0.45, 32.0), &mut self.esm_path, &tr("ESM model folder"));
                ui.text_field(id("bio-esm-seq"), Rect::new(body.x + w * 0.45 + 10.0, body.y, w * 0.55 - 10.0, 32.0), &mut self.esm_seq, &tr("Protein sequence"));
                let go = tr("Run");
                if ui.button(Rect::new(body.right() - 110.0, body.y, 110.0, 32.0), &go, ButtonKind::Primary) || (self.esm.is_none() && !self.esm_path.is_empty() && self.error.is_none()) {
                    if let Err(e) = self.run_esm() {
                        self.error = Some(e);
                    }
                }
                if let Some((c, scan)) = &self.esm {
                    let y = body.y + 44.0;
                    let half = (body.w - 20.0) / 2.0;
                    ui.label(Rect::new(body.x, y, half, 18.0), &tr("Predicted contacts (attention → contact head)"), 12.0, Font::Bold, t.ink);
                    let side = half.min(body.h - 70.0);
                    draw_matrix(ui, Rect::new(body.x, y + 22.0, side, side), c, &[]);
                    ui.label(Rect::new(body.x + half + 20.0, y, half, 18.0), &tr("Mutation effects: log p(mutant) − log p(wild type), site masked"), 12.0, Font::Bold, t.ink);
                    let tr_: Vec<Vec<f32>> = (0..20).map(|a| scan.iter().map(|r| r[a]).collect()).collect();
                    let cell = (half - 20.0) / scan.len().max(1) as f32;
                    draw_matrix(ui, Rect::new(body.x + half + 34.0, y + 22.0, cell * scan.len() as f32, cell * 20.0), &tr_, &[]);
                    for (k, a) in modeldive_engine::bio_esm::AMINO.chars().enumerate() {
                        ui.label(Rect::new(body.x + half + 20.0, y + 22.0 + k as f32 * cell, 14.0, cell), &a.to_string(), (cell * 0.8).min(11.0), Font::Mono, t.muted);
                    }
                } else {
                    super::empty(ui, Rect::new(body.x, body.y + 50.0, body.w, 200.0), &tr("No protein model"), &tr("Give the folder of an ESM-2 style checkpoint (config.json, model.safetensors, vocab.txt)."));
                }
            }
        }
    }

    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Bioinformatics view, tab {}. ", TAB_KEYS[self.tab]);
        if let Some(j) = &self.summary {
            s.push_str(&format!("Open file {}: {}. ", self.path, j.to_compact().chars().take(600).collect::<String>()));
        }
        if let Some(a) = &self.aln {
            s.push_str(&format!("Alignment score {}: {} / {}. ", a.score, a.a, a.b));
        }
        s.push_str(&format!("Algorithms: {}.", balgo::entries().iter().map(|e| e.id.clone()).collect::<Vec<_>>().join(", ")));
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        obj! {
            "tab" => TAB_KEYS[self.tab], "path" => self.path.clone(), "summary" => self.summary.clone().unwrap_or(Json::Null),
            "alignment" => self.aln.as_ref().map(|a| obj! { "score" => a.score, "a" => a.a.clone(), "b" => a.b.clone() }).unwrap_or(Json::Null),
            "tree" => self.tree.as_ref().map(|t| Json::from(t.to_newick())).unwrap_or(Json::Null),
            "algorithm" => self.algo_out.as_ref().map(|r| obj! { "id" => r.id.clone(), "result" => r.out.clone().unwrap_or(Json::Null), "steps" => r.steps.len() }).unwrap_or(Json::Null),
            "protein_model" => self.esm.as_ref().map(|(c, _)| obj! { "residues" => c.len() }).unwrap_or(Json::Null),
            "view" => obj! { "yaw" => self.angle as f64, "tilt" => self.pitch as f64, "zoom" => self.zoom as f64, "pick" => self.pick.map(Json::from).unwrap_or(Json::Null) },
            "brush" => self.brush.map(|(a, b)| Json::Array(vec![(a + 1).into(), (b + 1).into()])).unwrap_or(Json::Null),
            "genome" => self.genome.data(),
            "replay_step" => self.replay.map(|r| Json::from(r + 1)).unwrap_or(Json::Null),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use crate::catalog::spec::t;
        use ActionSpec as A;
        let data = t("object", "tab, path, summary, alignment, tree, algorithm (with steps), protein_model, view (yaw, tilt, zoom, pick), brush, replay_step.");
        vec![
            A::new("open", mark("Open a bioinformatics file"), "Open FASTA/FASTQ (also .gz), SAM, BAM, CRAM (v3.0/v3.1), VCF, BCF, GFF3/GTF, BED, PDB, mmCIF, Newick, AnnData (.h5ad: single-cell pipeline) or mzML (spectra) and summarise it (QC for reads); sequence, read, variant and feature files also become genome browser tracks.").path("path", "The file.").req().returns("data", data.clone()),
            A::new("tab", mark("Show a Bioinformatics tab"), "Switch tab: files, alignment, structure, tree, algorithms, protein or genome.").choice("tab", "The tab.", &TAB_KEYS).req(),
            A::new("align", mark("Align two sequences"), "Global Needleman–Wunsch alignment (match 1, mismatch −1, gap −1) of two sequences, shown with its DP table.").str("a", "First sequence.").req().str("b", "Second sequence.").req().returns("data", data.clone()),
            A::new("algorithm", mark("Run a bio algorithm"), "Run one of the bioinformatics algorithms on its built-in example (or text/pattern) with a step trace.").choice("id", "Algorithm id.", &ALGO_IDS).req().str("text", "Main input sequence.").str("pattern", "Second sequence or pattern.").returns("data", data.clone()),
            A::new("protein", mark("Run a protein language model"), "Run an ESM-2 style model folder on a protein sequence: contact map from attention and a masked-marginal mutation scan.").path("path", "The model folder.").req().str("sequence", "Protein sequence (one-letter).").req().long().returns("data", data.clone()),
            A::new("structure", mark("Turn, zoom or pick in the structure"), "Set the structure viewer's yaw and tilt (radians), zoom, and the picked residue (index along the chain; −1 clears).").num("yaw", "Rotation about the vertical axis.").num("tilt", "Tilt.").range(-1.5, 1.5).num("zoom", "Zoom factor.").range(0.3, 6.0).int("pick", "Residue index to pick.").str("style", "3-D representations, comma separated: ribbon, sticks, surface, contacts, attention, mutations.").bool("flat", "Use the flat 2-D projection instead of the 3-D stage.").returns("data", data.clone()),
            A::new("datasets3d", mark("Open the cells in Datasets 3-D"), "Hand the opened h5ad's cells (PC scores, label, cluster) to Datasets 3-D as a CSV and switch there.").returns("data", data.clone()),
            super::f3d::scene_spec("The structure viewer's 3-D stage (residues ca0…, ribbon, atoms, surface spheres, contacts, attention and mutation overlays): find a residue by its label (K12), focus, labels, walk inside."),
            A::new("brush", mark("Brush alignment columns"), "Select a column range of the pairwise alignment (1-based, inclusive); its DP cells light up. Omit both to clear.").int("from", "First column.").int("to", "Last column.").returns("data", data.clone()),
            A::new("replay", mark("Replay a step of the last algorithm run"), "Show traced step n (1-based) of the last bio algorithm run.").int("step", "Step number.").req().returns("data", data.clone()),
            A::new("genome", mark("Go to a place in the genome browser"), "Show a gene (by name) or a locus chrom:start-end (1-based) in the genome browser; optional zoom factor (<1 zooms in).").str("locus", "Gene name or chrom:start-end.").num("zoom", "Zoom factor about the centre.").range(0.01, 100.0).returns("data", data.clone()),
            A::new("read", mark("Read the Bioinformatics state"), "The open file's summary, alignment, tree, last algorithm run and protein model output size.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let r: Result<String, String> = match action {
            "open" => {
                let p = s("path")?;
                self.open(&p);
                match &self.error {
                    Some(e) => Err(e.clone()),
                    None => Ok(trf("Opened {}", &[&p])),
                }
            }
            "tab" => {
                let k = s("tab")?;
                self.tab = TAB_KEYS.iter().position(|x| *x == k)?;
                Ok(format!("Tab {k}"))
            }
            "align" => {
                self.a = s("a")?.chars().take(200).collect();
                self.b = s("b")?.chars().take(200).collect();
                self.tab = 1;
                self.align();
                Ok(format!("score {}", self.aln.as_ref().map(|a| a.score).unwrap_or(0.0)))
            }
            "algorithm" => {
                let idv = s("id")?;
                let es = balgo::entries();
                let k = es.iter().position(|e| e.id == idv)?;
                self.algo_pick = k;
                self.tab = 4;
                let inp = algo::Input { text: s("text").unwrap_or_default(), pat: s("pattern").unwrap_or_default(), ..Default::default() };
                self.run_algo(k, &inp);
                self.algo_out.as_ref().map(|r| r.out.clone()).unwrap_or(Err(String::new())).map(|j| j.to_compact())
            }
            "protein" => {
                self.esm_path = s("path")?;
                self.esm_seq = s("sequence")?;
                self.tab = 5;
                self.run_esm()
            }
            "structure" => {
                let n = |k: &str| args.get(k).and_then(Json::as_f64);
                if let Some(v) = n("yaw") {
                    self.angle = v as f32;
                }
                if let Some(v) = n("tilt") {
                    self.pitch = (v as f32).clamp(-1.5, 1.5);
                }
                if let Some(v) = n("zoom") {
                    self.zoom = (v as f32).clamp(0.3, 6.0);
                }
                if let Some(v) = s("style") {
                    match super::bio_mol3d::MolStyle::parse(&v) {
                        Ok(m) => self.mol = m,
                        Err(e) => return Some(format!("⚠ {e}")),
                    }
                }
                if let Some(v) = args.get("flat").and_then(Json::as_bool) {
                    self.flat = v;
                }
                if let Some(v) = n("pick") {
                    let l = self.structure_or_demo().ca().len();
                    self.pick = if v < 0.0 || v as usize >= l { None } else { Some(v as usize) };
                }
                self.tab = 2;
                Ok(self.data(_ctx).to_compact())
            }
            "brush" => {
                let n = |k: &str| args.get(k).and_then(Json::as_i64);
                if self.aln.is_none() {
                    self.align();
                }
                let cols = self.aln.as_ref().map(|a| a.a.chars().count()).unwrap_or(0);
                self.brush = match (n("from"), n("to")) {
                    (Some(a), Some(b)) if a >= 1 && b >= a && (b as usize) <= cols => Some((a as usize - 1, b as usize - 1)),
                    (None, None) => None,
                    _ => return Some(format!("⚠ {}", trf("Columns must lie in 1–{}", &[&cols]))),
                };
                self.tab = 1;
                Ok(self.data(_ctx).to_compact())
            }
            "replay" => {
                let k = args.get("step").and_then(Json::as_i64)?;
                if self.algo_out.is_none() {
                    self.run_algo(self.algo_pick, &algo::Input::default());
                }
                let ns = self.algo_out.as_ref().map(|r| r.steps.len()).unwrap_or(0);
                if k < 1 || k as usize > ns {
                    return Some(format!("⚠ {}", trf("Step must lie in 1–{}", &[&ns])));
                }
                self.replay = Some(k as usize - 1);
                self.tab = 4;
                Ok(self.data(_ctx).to_compact())
            }
            "genome" => {
                if !self.genome.has_data() {
                    self.genome = super::bio_genome::Genome::demo();
                }
                self.tab = 6;
                if let Some(l) = s("locus") {
                    if let Err(e) = self.genome.go(&l) {
                        return Some(format!("⚠ {e}"));
                    }
                }
                if let Some(z) = args.get("zoom").and_then(Json::as_f64) {
                    let c = (self.genome.start + self.genome.end) / 2.0;
                    self.genome.zoom(z, c);
                }
                self.genome.refresh();
                Ok(self.data(_ctx).to_compact())
            }
            "scene" => {
                if let Some(sc) = self.structure_scene() {
                    let key = format!("{}|{}|{:?}|{}|{}", self.path, self.mol.key(), self.pick, self.esm_attn.len(), self.esm.is_some());
                    self.stage.set(key, sc, 0.0);
                }
                self.tab = 2;
                return self.stage.op(args);
            }
            "datasets3d" => match self.hand_off() {
                Ok(t) => {
                    let p = t.dataset.clone().unwrap_or_default();
                    _ctx.go = Some(t);
                    Ok(obj! { "csv" => p.as_str(), "view" => "Datasets 3-D" }.to_compact())
                }
                Err(e) => Err(e),
            },
            "read" => Ok(self.data(_ctx).to_compact()),
            _ => return None,
        };
        Some(r.unwrap_or_else(|e| format!("⚠ {e}")))
    }

    /// The structure as a walk-inside room: C-alpha spheres (1 nm ≈ 0.1 m scaled up ×4), the
    /// backbone as edges, contacts (or the model's predicted contacts) as thin amber edges, and
    /// an alignment landscape (the DP table as a height field of small spheres) beside it.
    fn scene(&self, _ctx: &Ctx) -> Option<Scene> {
        self.build_scene()
    }
}

impl Bio {
    /// The structure on its own (Structure tab's stage): representations from `self.mol`.
    pub fn structure_scene(&self) -> Option<Scene> {
        let s = self.structure_or_demo();
        let l = s.ca().len();
        let contacts: Vec<(usize, usize, f32)> = match &self.esm {
            Some((cm, _)) if cm.len() == l => (0..l).flat_map(|i| (i + 4..l).map(move |j| (i, j))).filter(|&(i, j)| cm[i][j] > 0.5).map(|(i, j)| (i, j, cm[i][j])).collect(),
            _ => s.contacts(8.0, 4).into_iter().map(|(i, j, d)| (i, j, ((8.0 - d) / 8.0) as f32)).collect(),
        };
        let scan: &[Vec<f32>] = self.esm.as_ref().map(|e| e.1.as_slice()).unwrap_or(&[]);
        let ov = super::bio_mol3d::Overlays { contacts: &contacts, attention: &self.esm_attn, scan, pick: self.pick };
        let mut sc = super::bio_mol3d::structure_scene(&s, self.mol, &ov, &self.path);
        sc.title = tr("Bioinformatics");
        Some(sc)
    }

    /// The headset / world scene: the structure plus the alignment landscape, mutation-scan
    /// landscape and h5ad cells beside it.
    pub fn build_scene(&self) -> Option<Scene> {
        let mut sc = self.structure_scene()?;
        let mut nodes = std::mem::take(&mut sc.nodes);
        let edges = std::mem::take(&mut sc.edges);
        if !self.dp.is_empty() {
            let (lo, hi) = self.dp.iter().flatten().fold((f64::INFINITY, f64::NEG_INFINITY), |a, &x| (a.0.min(x), a.1.max(x)));
            let span = (hi - lo).max(1e-9);
            let path: std::collections::HashSet<(usize, usize)> = self.aln.as_ref().map(|a| a.path.iter().copied().collect()).unwrap_or_default();
            for (i, row) in self.dp.iter().enumerate().take(60) {
                for (j, &v) in row.iter().enumerate().take(60) {
                    let on = path.contains(&(i, j));
                    nodes.push(Node::sphere(format!("dp{i}_{j}"), "point", [1.0 + j as f32 * 0.05, 0.6 + ((v - lo) / span) as f32 * 0.5, -0.4 - i as f32 * 0.05], if on { 0.02 } else { 0.012 }, if on { [220, 70, 60] } else { [90, 140, 200] }).info(format!("H[{i}][{j}] = {v}")));
                }
            }
        }
        // Mutation-scan landscape: one sphere per (residue, amino acid), height = effect.
        if let Some((_, scan)) = &self.esm {
            let mx = scan.iter().flatten().fold(1e-6f32, |m, v| m.max(v.abs()));
            for (i, row) in scan.iter().enumerate() {
                for (a, &v) in row.iter().enumerate() {
                    let h = v / mx;
                    let col = if h < 0.0 { [220, (110.0 + 100.0 * (1.0 + h)) as u8, 90] } else { [80, 140, (160.0 + 90.0 * h) as u8] };
                    let aa = modeldive_engine::bio_esm::AMINO.chars().nth(a).unwrap_or('?');
                    nodes.push(Node::sphere(format!("scan{i}_{a}"), "point", [0.9 + i as f32 * 0.045, 0.9 + h * 0.3, -0.2 - a as f32 * 0.045], 0.013, col).info(format!("residue {} → {aa}: Δ log p {v:.2}", i + 1)));
                }
            }
        }
        if let Opened::Cells(c) = &self.opened {
            for (k, p) in c.pcs.iter().enumerate().take(4000) {
                let lab = c.labels.as_ref().map(|l| l.2[k]).unwrap_or(c.clusters[k]);
                let col = [[70u8, 130, 220], [220, 120, 60], [80, 170, 110], [170, 90, 200], [200, 180, 60], [60, 180, 190], [220, 80, 120], [120, 120, 120]][lab % 8];
                let pos = [-1.6 + 0.08 * p[0] as f32, 1.3 + 0.08 * p.get(1).copied().unwrap_or(0.0) as f32, -0.8 + 0.08 * p.get(2).copied().unwrap_or(0.0) as f32];
                nodes.push(Node::sphere(format!("cell{k}"), "point", pos, 0.012, col).info(format!("cell {k}, group {lab}")));
            }
        }
        sc.nodes = nodes;
        sc.edges = edges;
        Some(sc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_match_registry_and_fixtures_open() {
        let ids: Vec<String> = balgo::entries().into_iter().map(|e| e.id).collect();
        assert_eq!(ids, ALGO_IDS.to_vec());
        let mut b = Bio::default();
        b.align();
        assert_eq!(b.aln.as_ref().unwrap().score, 0.0);
        assert_eq!(b.dp[7][7], 0.0);
        let sc = b.build_scene().unwrap();
        assert!(sc.nodes.len() > 22 && sc.edges.len() > 21);
        assert_eq!(sc.style, "world");
        assert!(sc.nodes.iter().any(|n| n.id == "ca0" && n.label == "M1"));
        // h5ad → Datasets 3-D hand-off writes a CSV with PC scores, label, cluster and targets Datasets 3-D.
        let fix = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/bio2/fix/pbmc_csr.h5ad");
        if fix.exists() {
            let _dir = crate::settings::test_dir();
            b.open(&fix.to_string_lossy());
            let target = b.hand_off().unwrap();
            assert_eq!(target.view, "Datasets 3-D");
            let csv_path = target.dataset.unwrap();
            let csv = std::fs::read_to_string(&csv_path).unwrap();
            assert!(csv.starts_with("cell,label,cluster,pc1,"));
            assert_eq!(csv.lines().count(), 91); // header + 90 cells
            let (act, args) = target.action.unwrap();
            assert_eq!(act, "open");
            assert_eq!(args.get("method").and_then(Json::as_str), Some("umap"));
        }
    }
}
