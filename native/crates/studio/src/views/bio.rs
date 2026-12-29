//! Bioinformatics (ROADMAP 6v): open sequence / alignment / variant / feature / structure / tree
//! files (readers in `core::bio`), see QC, a track browser, a C-alpha structure viewer with its
//! contact map, a tree, a pairwise alignment with its DP table, run the bio algorithms
//! (`analysis::bio`, also in the Algorithms registry through `analysis::bio::register`) and a
//! protein language model (`engine::bio_esm`: contacts from attention, mutation scan). The
//! structure (with contacts or the model's predicted contacts) and the alignment landscape are the
//! view's 3-D scene (`View::scene`).

use std::sync::Arc;

use modeldive_analysis::{algo, bio as balgo, bio4};
use modeldive_core::bio::{self, Feature, Qc, Sam, Structure, Tree, Variant};
use modeldive_core::{bio_db, obj, Json};
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::{header, ActionSpec, View};
use crate::components::stagecraft::{self as sc, Player, Sign};
use crate::components::{pill_width, small_pill};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Node, Scene};
use crate::{Ctx, ModelKind};

#[path = "bio_show.rs"]
mod show;

/// Proteins shown at one press: key, UniProt accession (AlphaFold DB, then the local cache). The
/// first is built in and needs no network.
const SHOWCASE: [(&str, &str); 6] = [("example", ""), ("insulin", "P01308"), ("gfp", "P42212"), ("hemoglobin", "P68871"), ("p53", "P04637"), ("lysozyme", "P61626")];
const SHOWCASE_KEYS: [&str; 6] = ["example", "insulin", "gfp", "hemoglobin", "p53", "lysozyme"];

const TABS: [&str; 8] = ["Files", "Alignment", "Structure", "Tree", "Algorithms", "Protein model", "Genome browser", mark("Life")];
/// The ids of `analysis::bio::entries()` (checked by a test).
pub const ALGO_IDS: [&str; 33] = [
    "bio.needleman_wunsch", "bio.smith_waterman", "bio.gotoh", "bio.banded", "bio.kmer", "bio.fm_index", "bio.seed_extend", "bio.de_bruijn", "bio.upgma",
    "bio.neighbor_joining", "bio.viterbi", "bio.forward_backward", "bio.profile_hmm", "bio.gibbs_motif", "bio.nussinov", "bio.zuker", "bio.kabsch", "bio.single_cell",
    "bio.progressive_msa", "bio.blast", "bio.olc", "bio.variant_caller", "bio.ml_phylogeny", "bio.leiden", "bio.zuker_turner",
    "bio.plddt_confidence", "bio.pae_domains", "bio.tm_score", "bio.lddt", "bio.dssp_ss", "bio.contact_order", "bio.foldseek_3di", "bio.protein_physicochem",
];
const TAB_KEYS: [&str; 8] = ["files", "alignment", "structure", "tree", "algorithms", "protein", "genome", "life"];

struct AfFetch {
    bundle: bio_db::AlphaFoldBundle,
    plddt: bio4::PlddtReport,
    pae_report: Option<bio4::PaeReport>,
    interpro: Vec<bio_db::InterProDomain>,
    compare: Option<Result<(String, bio4::StructCompare), String>>,
}

struct PdbFetch {
    bundle: bio_db::PdbBundle,
    compare: bool,
}

enum OpenOutcome {
    Indexed {
        path: String,
        kind: &'static str,
        size: u64,
    },
    Whole {
        path: String,
        kind: &'static str,
        raw: Vec<u8>,
        data: Vec<u8>,
        opened: Opened,
        summary: Option<Json>,
    },
}

const MAX_WHOLE_BIO: u64 = 256 * 1024 * 1024;
const MAX_GUNZIP_BYTES: usize = 512 * 1024 * 1024;

/// Capped gunzip check: verifies gzip magic (`0x1f 0x8b`), caps expanded output at 512 MiB, and
/// always surfaces decompression errors instead of silently returning empty bytes.
fn safe_gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b {
        let out = bio::gunzip(data).map_err(|e| trf("Could not decompress gzip file: {}", &[&e]))?;
        if out.len() > MAX_GUNZIP_BYTES {
            return Err(tr("Decompressed file exceeds the 512 MB safety limit."));
        }
        Ok(out)
    } else {
        Ok(data.to_vec())
    }
}

fn load_bio_file(path: &str, refs: &[(String, String)], cancelled: &dyn Fn() -> bool) -> Result<OpenOutcome, String> {
    if cancelled() {
        return Err(tr("Cancelled"));
    }
    if let Some(k) = indexed_kind(path) {
        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let has_idx = [".bai", ".csi", ".tbi", ".crai"].iter().any(|x| std::path::Path::new(&format!("{path}{x}")).exists())
            || path.strip_suffix(".bam").map(|p| std::path::Path::new(&format!("{p}.bai")).exists() || std::path::Path::new(&format!("{p}.csi")).exists()).unwrap_or(false)
            || path.strip_suffix(".cram").map(|p| std::path::Path::new(&format!("{p}.crai")).exists()).unwrap_or(false);
        if size > BIG_FILE || (has_idx && std::env::var("MODELDIVE_BIO_WHOLE").is_err()) {
            return Ok(OpenOutcome::Indexed { path: path.to_string(), kind: k, size });
        }
    }
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.len() > MAX_WHOLE_BIO {
            return Err(trf("File is too large to load whole ({}); provide a .bai / .csi / .tbi / .crai index next to it.", &[&crate::util::bytes(meta.len() as f64)]));
        }
    }
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    if cancelled() {
        return Err(tr("Cancelled"));
    }
    let raw = safe_gunzip(&data)?;
    if cancelled() {
        return Err(tr("Cancelled"));
    }
    let Some(kind) = bio::sniff(path, &raw) else {
        return Err(tr("Not a recognised bioinformatics file"));
    };
    let mut cram_summary: Option<Json> = None;
    let opened: Opened = match kind {
        "fasta" => bio::read_fasta(&raw).map(|v| Opened::Seqs(bio::qc(&v), false))?,
        "fastq" => bio::read_fastq(&raw).map(|v| Opened::Seqs(bio::qc(&v), true))?,
        "sam" => bio::read_sam(&raw).map(Opened::Sam)?,
        "bam" => bio::read_bam(&data).map(Opened::Sam)?,
        "cram" => bio::read_cram_with_refs(&data, refs).map(|c| {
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
        })?,
        "vcf" => bio::read_vcf(&raw).map(|v| Opened::Vcf(v.vars))?,
        "bcf" => modeldive_core::bio_bin::read_bcf(&data).map(|v| Opened::Vcf(v.vars))?,
        "gff" => bio::read_gff(&raw).map(Opened::Features)?,
        "bed" => bio::read_bed(&raw).map(Opened::Features)?,
        "pdb" => bio::read_pdb(&raw).map(Opened::Structure)?,
        "h5ad" => modeldive_core::bio_h5ad::read_h5ad(&data).map(|a| Opened::Cells(Box::new(cells_of(&a))))?,
        "mzml" => modeldive_core::bio_mzml::read_mzml(&raw).map(|s| Opened::Spectra(s, 0))?,
        "mmcif" => bio::read_mmcif(&raw).map(Opened::Structure)?,
        _ => bio::read_newick(&String::from_utf8_lossy(&raw)).map(Opened::Tree)?,
    };
    let summary = cram_summary.or_else(|| bio::summarize(path, &data).ok());
    Ok(OpenOutcome::Whole { path: path.to_string(), kind, raw, data, opened, summary })
}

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
    /// One cell's counts and one gene's averages, for the cards of the Equations mode.
    pub sample: super::eqflow::bio::CellSample,
}

pub fn cells_of(a: &modeldive_core::bio_h5ad::AnnData) -> Cells {
    let x: Vec<Vec<f64>> = a.x.iter().map(|r| r.iter().map(|&v| v as f64).collect()).collect();
    let (pcs, umap, clusters) = modeldive_analysis::bio3::sc_pipeline(&x, 7);
    let labels = a.labels();
    let ari = labels.as_ref().map(|l| balgo::ari(&clusters, &l.2));
    let sample = cell_sample(&x, &a.var_names, &clusters);
    Cells { n: x.len(), genes: a.var_names.len(), umap, pcs, clusters, labels, ari, sample }
}

/// The first cell's twelve strongest genes, and the gene whose average differs most between
/// cluster 0 and the rest (counts per ten thousand).
fn cell_sample(x: &[Vec<f64>], names: &[String], clusters: &[usize]) -> super::eqflow::bio::CellSample {
    let Some(first) = x.first() else { return Default::default() };
    let mut top: Vec<usize> = (0..first.len()).collect();
    top.sort_by(|a, b| first[*b].total_cmp(&first[*a]));
    top.truncate(12);
    let name = |j: usize| names.get(j).cloned().unwrap_or_else(|| format!("{}", j + 1));
    let (mut inside, mut outside) = (vec![0.0; first.len()], vec![0.0; first.len()]);
    let (mut ni, mut no) = (0.0f64, 0.0f64);
    for (r, c) in x.iter().zip(clusters) {
        let t = r.iter().sum::<f64>().max(1e-12);
        let sum = if *c == 0 { ni += 1.0; &mut inside } else { no += 1.0; &mut outside };
        for (s, v) in sum.iter_mut().zip(r) {
            *s += v / t * 1e4;
        }
    }
    let gene = (ni > 0.0 && no > 0.0).then(|| {
        let l = |j: usize| ((inside[j] / ni + 1.0) / (outside[j] / no + 1.0)).log2().abs();
        (0..first.len()).max_by(|a, b| l(*a).total_cmp(&l(*b))).map(|j| (name(j), inside[j] / ni, outside[j] / no))
    });
    super::eqflow::bio::CellSample { counts: top.iter().map(|j| first[*j]).collect(), names: top.iter().map(|j| name(*j)).collect(), total: first.iter().sum(), gene: gene.flatten() }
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
    tree_demo: bool,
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
    /// Equations mode: the column, letter or place its cards look at.
    eq_at: usize,
    algo_pick: usize,
    algo_out: Option<algo::Run>,
    /// What the last algorithm ran on (its scene draws the input).
    algo_input: algo::Input,
    esm_path: String,
    esm_seq: String,
    esm: Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>,
    esm_job: Option<Job<Arc<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<f32>)>>>,
    genome: super::bio_genome::Genome,
    /// The Life tab: the processes of life itself, worked out from a DNA sequence.
    life: super::bio_life::Life,
    /// Per-residue attention received (last layer, mean over heads), from the protein model.
    esm_attn: Vec<f32>,
    /// Structure viewer on `f3d::Stage`: representations shown, and the flat 2-D fallback.
    mol: super::bio_mol3d::MolStyle,
    color_mode: super::bio_mol3d::ColorMode,
    stage: super::f3d::Stage,
    stage_down: Option<(f32, f32)>,
    flat: bool,
    /// Native DeepMind AlphaFold DB / UniProtKB / RCSB PDB / InterPro state.
    db_query: String,
    open_job: Option<Job<Box<OpenOutcome>>>,
    af_job: Option<Job<Arc<AfFetch>>>,
    uniprot_job: Option<Job<Arc<Vec<bio_db::UniProtHit>>>>,
    pdb_job: Option<Job<Arc<PdbFetch>>>,
    uniprot_hits: Vec<bio_db::UniProtHit>,
    af_entry: Option<bio_db::AlphaFoldEntry>,
    pae: Option<bio_db::PaeMatrix>,
    pae_report: Option<bio4::PaeReport>,
    plddt_report: Option<bio4::PlddtReport>,
    interpro: Vec<bio_db::InterProDomain>,
    struct_compare: Option<(String, bio4::StructCompare)>,
    /// Cached flattened contact matrix `(path, n_residues, has_esm, values)` so drawing never rebuilds O(L²) per frame.
    contact_cache: Option<(String, usize, bool, Vec<f32>)>,
    show_pae: bool,
    advanced: bool,
    aln_match: f64,
    aln_mismatch: f64,
    aln_gap: f64,
    /// Algorithms: the family whose cards are open (None = the one of the algorithm shown).
    algo_group: Option<usize>,
    /// How far the row of cards is scrolled when it is one row, and the card last brought into sight.
    algo_scroll: f32,
    algo_seen: usize,
    algo_player: Player,
    /// Alignment: how far the table is filled and the path read back, and whether a new
    /// alignment still waits to be played.
    aln_step: usize,
    aln_player: Player,
    aln_fresh: bool,
    /// Tree: how far it has grown, and the tree that was last seen growing.
    tree_step: usize,
    tree_player: Player,
    tree_seen: String,
    /// Structure: turning slowly by itself (0 not begun, 1 turning, 2 touched: left alone).
    turning: u8,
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
            a: EXAMPLE_A.into(),
            b: EXAMPLE_B.into(),
            aln: None,
            dp: Vec::new(),
            structure: None,
            tree: None,
            tree_demo: false,
            angle: 0.6,
            pitch: 0.35,
            zoom: 1.0,
            pick: None,
            drag: None,
            brush: None,
            brush_anchor: None,
            replay: None,
            eq_at: 0,
            algo_pick: 0,
            algo_out: None,
            algo_input: algo::Input::default(),
            esm_path: std::env::var("MODELDIVE_BIO_ESM").unwrap_or_default(),
            esm_seq: "MKTAYIAKQRQISFVKSHFSRQ".into(),
            esm: None,
            esm_job: None,
            genome: super::bio_genome::Genome::default(),
            life: super::bio_life::Life::default(),
            esm_attn: Vec::new(),
            mol: std::env::var("MODELDIVE_BIO_STYLE").ok().and_then(|v| super::bio_mol3d::MolStyle::parse(&v).ok()).unwrap_or_default(),
            color_mode: std::env::var("MODELDIVE_BIO_COLOR").ok().and_then(|v| super::bio_mol3d::ColorMode::parse(&v).ok()).unwrap_or_default(),
            stage: super::f3d::Stage::with_nav(),
            stage_down: None,
            flat: std::env::var("MODELDIVE_BIO_FLAT").is_ok(),
            db_query: "P04637".into(),
            open_job: None,
            af_job: None,
            uniprot_job: None,
            pdb_job: None,
            uniprot_hits: Vec::new(),
            af_entry: None,
            pae: None,
            pae_report: None,
            plddt_report: None,
            interpro: Vec::new(),
            struct_compare: None,
            contact_cache: None,
            show_pae: false,
            advanced: false,
            aln_match: 1.0,
            aln_mismatch: -1.0,
            aln_gap: -1.0,
            algo_group: None,
            algo_scroll: 0.0,
            algo_seen: usize::MAX,
            algo_player: Player::default(),
            aln_step: usize::MAX,
            aln_player: Player::default(),
            aln_fresh: true,
            tree_step: usize::MAX,
            tree_player: Player::default(),
            tree_seen: String::new(),
            turning: 0,
        }
    }
}

impl Bio {
    fn apply_open_outcome(&mut self, out: OpenOutcome) {
        self.contact_cache = None;
        match out {
            OpenOutcome::Indexed { path, kind, size } => {
                self.path = path.clone();
                match self.genome.open_indexed(kind, &path) {
                    Ok(m) => {
                        self.summary = Some(obj! { "file" => path, "format" => kind, "bytes" => size as f64, "opened" => m, "genome" => self.genome.data() });
                        self.opened = Opened::None;
                        self.tab = 6;
                    }
                    Err(e) => self.error = Some(e),
                }
            }
            OpenOutcome::Whole { path, kind, raw, data, opened, summary } => {
                self.path = path;
                if let Err(e) = self.genome.add_file(kind, &raw, &data) {
                    self.error = Some(e);
                }
                if let Opened::Structure(s) = &opened {
                    self.structure = Some(s.clone());
                    self.af_entry = None;
                    self.pae = None;
                    self.pae_report = None;
                    self.interpro.clear();
                    self.struct_compare = None;
                    self.show_pae = false;
                    if s.looks_like_alphafold() {
                        self.plddt_report = Some(bio4::analyze_plddt(&s.ca_plddt()));
                        self.color_mode = super::bio_mol3d::ColorMode::Plddt;
                    } else {
                        self.plddt_report = None;
                    }
                    self.tab = 2;
                }
                if let Opened::Tree(t) = &opened {
                    self.tree = Some(t.clone());
                    self.tree_demo = false;
                    self.tab = 3;
                }
                self.summary = summary;
                self.opened = opened;
            }
        }
    }

    /// Synchronous open helper (used by tests & scripted env startup).
    pub fn open(&mut self, path: &str) {
        self.path = path.to_string();
        self.error = None;
        let refs = self.genome.refs.clone();
        match load_bio_file(path, &refs, &|| false) {
            Ok(out) => self.apply_open_outcome(out),
            Err(e) => self.error = Some(e),
        }
    }

    /// Non-blocking cancellable open on a worker thread (used by interactive UI & catalog actions).
    pub fn start_open(&mut self, path: &str) {
        self.path = path.to_string();
        self.error = None;
        let p_owned = path.to_string();
        let refs = self.genome.refs.clone();
        self.open_job = Some(
            Job::spawn(move |prog| {
                prog.set(0.15, trf("Opening {}", &[&p_owned]));
                load_bio_file(&p_owned, &refs, &|| prog.cancelled()).map(Box::new)
            })
            .named(&tr("Opening bioinformatics file")),
        );
    }

    fn bio_cache_dir() -> std::path::PathBuf {
        crate::settings::dir().join("bio_cache")
    }

    fn apply_alphafold(&mut self, res: AfFetch) {
        self.error = None;
        self.contact_cache = None;
        self.path = format!("alphafold:{}", res.bundle.entry.uniprot_accession);
        self.structure = Some(res.bundle.structure.clone());
        self.af_entry = Some(res.bundle.entry.clone());
        self.plddt_report = Some(res.plddt);
        self.pae = res.bundle.pae;
        self.pae_report = res.pae_report;
        self.interpro = res.interpro;
        self.struct_compare = None;
        if let Some(cmp_res) = res.compare {
            match cmp_res {
                Ok(pair) => self.struct_compare = Some(pair),
                Err(e) => self.error = Some(e),
            }
        }
        self.color_mode = super::bio_mol3d::ColorMode::Plddt;
        if self.pae.is_some() {
            self.show_pae = true;
        }
        let seq = if res.bundle.entry.sequence.is_empty() { res.bundle.structure.sequence() } else { res.bundle.entry.sequence.clone() };
        if !seq.is_empty() {
            self.esm_seq = seq.chars().take(512).collect();
        }
        self.summary = Some(obj! {
            "source" => "DeepMind AlphaFold DB",
            "uniprot" => res.bundle.entry.uniprot_accession.as_str(),
            "gene" => res.bundle.entry.gene.as_str(),
            "organism" => res.bundle.entry.organism.as_str(),
            "residues" => res.bundle.structure.ca().len(),
            "mean_plddt" => self.plddt_report.as_ref().map(|p| p.mean).unwrap_or(0.0),
            "pae_domains" => self.pae_report.as_ref().map(|p| p.domains.len()).unwrap_or(0),
            "cached" => res.bundle.from_cache,
        });
        self.opened = Opened::Structure(res.bundle.structure);
        self.tab = 2;
    }

    fn start_alphafold(&mut self, uniprot_id: &str) {
        self.start_alphafold_with_compare(uniprot_id, None);
    }

    fn start_alphafold_with_compare(&mut self, uniprot_id: &str, compare_pdb: Option<String>) {
        let acc = uniprot_id.trim().to_string();
        if acc.is_empty() {
            self.error = Some(tr("Enter a UniProt accession (for example P04637)"));
            return;
        }
        self.error = None;
        let cache = Self::bio_cache_dir();
        let offline = modeldive_core::remote::offline();
        self.af_job = Some(
            Job::spawn(move |p| {
                p.set(0.15, trf("Fetching AlphaFold DB structure {}", &[&acc]));
                let bundle = bio_db::fetch_alphafold(&acc, &cache, offline)?;
                p.set(0.60, tr("Analysing pLDDT confidence and PAE domains"));
                let plddt = bio4::analyze_plddt(&bundle.structure.ca_plddt());
                let pae_report = bundle.pae.as_ref().map(|m| bio4::analyze_pae(&m.values));
                p.set(0.80, tr("Fetching InterPro domains"));
                let interpro = bio_db::fetch_interpro_domains(&bundle.entry.uniprot_accession, &cache, offline).unwrap_or_default();
                let compare = compare_pdb.map(|pid| {
                    p.set(0.90, trf("Fetching RCSB PDB structure {}", &[&pid]));
                    bio_db::fetch_pdb(&pid, &cache, offline)
                        .map(|exp| {
                            let cmp = bio4::compare_structures(&bundle.structure, &exp.structure);
                            (exp.pdb_id, cmp)
                        })
                        .map_err(|e| trf("PDB comparison failed ({}): {}", &[&pid, &e]))
                });
                Ok(Arc::new(AfFetch { bundle, plddt, pae_report, interpro, compare }))
            })
            .named(&tr("AlphaFold DB")),
        );
    }

    fn start_uniprot(&mut self, query: &str) {
        self.start_uniprot_limit(query, 6);
    }

    fn start_uniprot_limit(&mut self, query: &str, limit: usize) {
        let q = query.trim().to_string();
        if q.is_empty() {
            self.error = Some(tr("Enter a gene, protein name or UniProt ID"));
            return;
        }
        self.error = None;
        let offline = modeldive_core::remote::offline();
        self.uniprot_job = Some(
            Job::spawn(move |p| {
                p.set(0.25, trf("Searching UniProtKB for {}", &[&q]));
                bio_db::search_uniprot(&q, limit, offline).map(Arc::new)
            })
            .named(&tr("UniProtKB")),
        );
    }

    fn start_pdb(&mut self, pdb_id: &str, compare: bool) {
        let id = pdb_id.trim().to_string();
        if id.is_empty() {
            self.error = Some(tr("Enter a 4-character PDB ID (for example 1TUP)"));
            return;
        }
        self.error = None;
        let cache = Self::bio_cache_dir();
        let offline = modeldive_core::remote::offline();
        self.pdb_job = Some(
            Job::spawn(move |p| {
                p.set(0.25, trf("Fetching RCSB PDB structure {}", &[&id]));
                let bundle = bio_db::fetch_pdb(&id, &cache, offline)?;
                Ok(Arc::new(PdbFetch { bundle, compare }))
            })
            .named(&tr("RCSB PDB")),
        );
    }

    fn poll_db_jobs(&mut self, ui: &mut Ui) {
        if let Some(job) = self.open_job.as_mut() {
            if job.done().is_some() {
                if let Some(res) = self.open_job.take().and_then(|mut j| j.result.take()) {
                    match res {
                        Ok(out) => self.apply_open_outcome(*out),
                        Err(e) => self.error = Some(e),
                    }
                }
            } else {
                ui.state.animating = true;
            }
        }
        if let Some(job) = self.af_job.as_mut() {
            match job.done() {
                None => ui.state.animating = true,
                Some(Ok(res)) => {
                    let out = AfFetch {
                        bundle: res.bundle.clone(),
                        plddt: res.plddt.clone(),
                        pae_report: res.pae_report.clone(),
                        interpro: res.interpro.clone(),
                        compare: res.compare.clone(),
                    };
                    self.af_job = None;
                    self.apply_alphafold(out);
                }
                Some(Err(e)) => {
                    self.error = Some(e.clone());
                    self.af_job = None;
                }
            }
        }
        if let Some(job) = self.uniprot_job.as_mut() {
            match job.done() {
                None => ui.state.animating = true,
                Some(Ok(hits)) => {
                    self.uniprot_hits = (**hits).clone();
                    self.uniprot_job = None;
                }
                Some(Err(e)) => {
                    self.error = Some(e.clone());
                    self.uniprot_job = None;
                }
            }
        }
        if let Some(job) = self.pdb_job.as_mut() {
            match job.done() {
                None => ui.state.animating = true,
                Some(Ok(res)) => {
                    let b = res.bundle.clone();
                    let compare = res.compare;
                    self.pdb_job = None;
                    if compare {
                        let cur = self.structure_or_demo();
                        let cmp = bio4::compare_structures(&cur, &b.structure);
                        self.struct_compare = Some((b.pdb_id.clone(), cmp));
                    } else {
                        self.contact_cache = None;
                        self.path = format!("pdb:{}", b.pdb_id);
                        self.structure = Some(b.structure.clone());
                        self.af_entry = None;
                        self.pae = None;
                        self.pae_report = None;
                        self.plddt_report = None;
                        self.interpro.clear();
                        self.struct_compare = None;
                        self.show_pae = false;
                        self.color_mode = super::bio_mol3d::ColorMode::Chain;
                        self.summary = Some(b.to_json());
                        self.opened = Opened::Structure(b.structure);
                        self.tab = 2;
                    }
                }
                Some(Err(e)) => {
                    self.error = Some(e.clone());
                    self.pdb_job = None;
                }
            }
        }
        if let Some(job) = self.esm_job.as_mut() {
            match job.done() {
                None => {
                    if ui.state.reduced_motion {
                        ui.wake_in(0.15);
                    } else {
                        ui.state.animating = true;
                    }
                }
                Some(Ok(res)) => {
                    let (c, scan, attn) = (**res).clone();
                    self.esm = Some((c, scan));
                    self.esm_attn = attn;
                    self.contact_cache = None;
                    self.error = None;
                    self.esm_job = None;
                }
                Some(Err(e)) => {
                    self.error = Some(e.clone());
                    self.esm_job = None;
                }
            }
        }
    }

    fn start_esm(&mut self) {
        let path = self.esm_path.clone();
        let seq = self.esm_seq.clone();
        self.error = None;
        self.esm_job = Some(
            Job::spawn(move |p| {
                p.set(0.15, "Loading protein model…");
                let m = modeldive_engine::bio_esm::Esm::open(std::path::Path::new(&path))?;
                p.set(0.45, "Running forward pass…");
                let o = m.forward(&m.encode(&seq));
                let c = m.contacts(&o);
                let mut esm_attn = Vec::new();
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
                    esm_attn = a.iter().map(|v| v / mx).collect();
                }
                p.set(0.75, "Scanning residue mutations…");
                let scan = m.mutation_scan(&seq);
                Ok(Arc::new((c, scan, esm_attn)))
            })
            .named(&tr("Protein language model")),
        );
    }

    /// Is there something on this tab that its cards can work out?
    fn has_equations(&self) -> bool {
        match self.tab {
            0 => matches!(self.opened, Opened::Seqs(..) | Opened::Sam(_) | Opened::Vcf(_) | Opened::Cells(_) | Opened::Spectra(..) | Opened::Structure(_) | Opened::Tree(_)),
            1 => self.aln.is_some(),
            3 => self.tree.is_some(),
            2 | 4 => true,
            5 => self.esm.is_some(),
            _ => false,
        }
    }

    /// The Equations mode of every tab but Algorithms, on the data that is open.
    fn draw_equations(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        use super::eqflow::{bio as cards, Event, Knob, Opts, Stage};
        type Build<'a> = Box<dyn FnOnce() -> Vec<Stage> + 'a>;
        let mut knobs = Vec::new();
        let places = |n: usize, name: &'static str| (0..n.min(400)).map(|k| trf(name, &[&(k + 1)])).collect::<Vec<_>>();
        let at = self.eq_at;
        let demo;
        let me: &Bio = self;
        let (key, build): (String, Build) = match me.tab {
            0 => match &me.opened {
                Opened::Seqs(q, _) => {
                    let n = q.per_base_q.len();
                    if n > 0 {
                        knobs.push(Knob { name: tr("Place"), options: places(n, mark("Letter {}")), value: at.min(n - 1) });
                    }
                    (format!("seqs:{}:{}", q.reads, q.bases), Box::new(move || cards::reads(q, at)))
                }
                Opened::Sam(s) => {
                    let (name, len) = s.refs.first().cloned().unwrap_or_default();
                    (
                        format!("sam:{name}:{}", s.recs.len()),
                        Box::new(move || {
                            let bases = s.recs.iter().filter(|x| x.flag & 4 == 0 && x.rname == name).map(|x| bio::ref_span(&x.cigar) as usize).sum();
                            cards::coverage(&name, len as usize, bases)
                        }),
                    )
                }
                Opened::Vcf(v) => (format!("vcf:{}", v.len()), Box::new(|| cards::variants(v))),
                Opened::Cells(c) => (format!("cells:{}:{}", c.n, c.genes), Box::new(|| cards::cells(&c.sample))),
                Opened::Spectra(v, k) => (format!("ms:{k}"), Box::new(move || v.get(*k).map(cards::spectrum).unwrap_or_default())),
                Opened::Structure(s) => (format!("structure:{}", s.atoms.len()), {
                    let k = me.pick.unwrap_or(0);
                    Box::new(move || cards::structure(s, k))
                }),
                Opened::Tree(t) => (format!("tree:{}", t.nodes.len()), Box::new(|| cards::tree(t))),
                _ => return,
            },
            1 => {
                let Some(a) = &me.aln else { return };
                let n = a.path.iter().filter(|p| **p != (0, 0)).count();
                let k = at.min(n.saturating_sub(1));
                knobs.push(Knob { name: tr("Column"), options: places(n, mark("Column {}")), value: k });
                (format!("{}:{}:{}:{}:{}", me.a, me.b, me.aln_match, me.aln_mismatch, me.aln_gap), Box::new(move || cards::alignment(&me.a, &me.b, &me.dp, &a.path, (&a.a, &a.b), (me.aln_match, me.aln_mismatch, me.aln_gap), k)))
            }
            2 => {
                let s: &Structure = match &me.structure {
                    Some(s) => s,
                    None => {
                        demo = demo_structure();
                        &demo
                    }
                };
                let n = s.ca().len();
                let k = me.pick.unwrap_or(0).min(n.saturating_sub(1));
                knobs.push(Knob { name: tr("Residue"), options: s.ca().iter().take(400).map(|c| format!("{} {}", c.2, c.1)).collect(), value: k });
                (format!("{}:{n}", me.path), Box::new(move || cards::structure(s, k)))
            }
            3 => {
                let Some(t) = &me.tree else { return };
                (format!("tree:{}", t.nodes.len()), Box::new(|| cards::tree(t)))
            },
            _ => {
                let Some((c, scan)) = &me.esm else { return };
                let k = at.min(scan.len().saturating_sub(1));
                knobs.push(Knob { name: tr("Place"), options: places(scan.len(), mark("Letter {}")), value: k });
                (format!("{}:{}", me.esm_seq, scan.len()), Box::new(move || cards::mutations(&me.esm_seq, scan, c, k)))
            }
        };
        let o = Opts { view: "Bioinformatics", knobs, status: String::new(), live: false, action: "equations" };
        let key = format!("{}:{at}:{:?}:{key}", self.tab, self.pick);
        for e in ctx.eq.show(ui, r, "biology", key, &o, || {
            let stages = build();
            Box::new(move || if stages.is_empty() { Err(tr("Nothing here can be worked out as an equation yet.")) } else { Ok(stages) })
        }) {
            let Event::Knob(_, v) = e;
            if self.tab == 2 {
                self.pick = Some(v);
            } else {
                self.eq_at = v;
            }
        }
    }

    fn align(&mut self) {
        let (m_sc, mm_sc, gap_sc) = (self.aln_match, self.aln_mismatch, self.aln_gap);
        let mut t = algo::Tracer::new(1);
        let a = balgo::nw(&self.a, &self.b, m_sc, mm_sc, gap_sc, None, &mut t);
        // Single O(nm) Needleman-Wunsch DP pass over chars (replaces O(n²m²) nested nw calls).
        let ac: Vec<char> = self.a.chars().collect();
        let bc: Vec<char> = self.b.chars().collect();
        let (n, m) = (ac.len(), bc.len());
        let mut dp = vec![vec![0.0; m + 1]; n + 1];
        for (i, row) in dp.iter_mut().enumerate() {
            row[0] = i as f64 * gap_sc;
        }
        for (j, cell) in dp[0].iter_mut().enumerate() {
            *cell = j as f64 * gap_sc;
        }
        for i in 1..=n {
            for j in 1..=m {
                let sub = if ac[i - 1] == bc[j - 1] { m_sc } else { mm_sc };
                dp[i][j] = (dp[i - 1][j - 1] + sub).max(dp[i - 1][j] + gap_sc).max(dp[i][j - 1] + gap_sc);
            }
        }
        self.dp = dp;
        self.aln = Some(a);
        self.aln_fresh = true;
    }

    /// Load a built-in offline protein structure, DNA alignment pair, and demo genome immediately.
    fn load_offline_demo(&mut self) {
        self.error = None;
        self.contact_cache = None;
        let demo = demo_structure();
        self.path = "demo:helix-turn-helix (offline)".into();
        self.structure = Some(demo.clone());
        self.af_entry = None;
        self.pae = None;
        self.pae_report = None;
        self.plddt_report = None;
        self.interpro.clear();
        self.struct_compare = None;
        self.show_pae = false;
        self.color_mode = super::bio_mol3d::ColorMode::Chain;
        self.a = "ATGCGATACGTTAGCTAG".into();
        self.b = "ATGCGCTACGTAAGCTAG".into();
        self.align();
        if !self.genome.has_data() {
            self.genome = super::bio_genome::Genome::demo();
        }
        self.summary = Some(obj! {
            "source" => "Offline sample (built-in)",
            "protein" => "synthetic helix-turn-helix",
            "residues" => demo.ca().len(),
            "dna_sample" => "ATGCGATACGTTAGCTAG (18 bp)",
            "mode" => "offline",
        });
        self.opened = Opened::Structure(demo);
        self.tab = 2;
    }

    /// Draw ready 1-click DeepMind AlphaFold DB, RCSB PDB, and UniProtKB database starters.
    /// In `compact` mode (Structure toolbar), draws two single-line color-coded icon strips.
    /// In full mode (Files hub), draws a rich 3-column scientific database & local-formats dashboard.
    fn draw_db_starters(&mut self, ui: &mut Ui, area: Rect, compact: bool) -> f32 {
        let t = ui.theme.clone();
        // (accession, title, role_subtitle, compact_label, url)
        const AF_ENTRIES: [(&str, &str, &str, &str, &str); 5] = [
            ("P04637", mark("p53 Tumor Suppressor"), mark("DNA repair & oncology"), mark("AlphaFold · p53 (P04637)"), "https://alphafold.ebi.ac.uk/entry/P04637"),
            ("P01308", mark("Human Insulin"), mark("Metabolic peptide hormone"), mark("AlphaFold · Insulin (P01308)"), "https://alphafold.ebi.ac.uk/entry/P01308"),
            ("P68871", mark("Hemoglobin Beta"), mark("Oxygen transport globin"), mark("AlphaFold · Hemoglobin (P68871)"), "https://alphafold.ebi.ac.uk/entry/P68871"),
            ("P42212", mark("GFP Fluorophore"), mark("Beta-barrel fluorescent tag"), mark("AlphaFold · GFP (P42212)"), "https://alphafold.ebi.ac.uk/entry/P42212"),
            ("P0DTC2", mark("SARS-CoV-2 Spike"), mark("Viral surface glycoprotein"), mark("AlphaFold · Spike (P0DTC2)"), "https://alphafold.ebi.ac.uk/entry/P0DTC2"),
        ];
        const PDB_ENTRIES: [(&str, &str, &str, &str, &str); 4] = [
            ("1UBQ", mark("Ubiquitin"), mark("Classic 76-aa regulatory fold"), mark("PDB · 1UBQ (Ubiquitin)"), "https://www.rcsb.org/structure/1UBQ"),
            ("1BNA", mark("B-DNA Double Helix"), mark("Drew–Dickerson dodecamer"), mark("PDB · 1BNA (DNA Helix)"), "https://www.rcsb.org/structure/1BNA"),
            ("4HHB", mark("Deoxyhemoglobin"), mark("Tetrameric heme complex"), mark("PDB · 4HHB (Hemoglobin)"), "https://www.rcsb.org/structure/4HHB"),
            ("1CRN", mark("Crambin"), mark("Ultra-high 0.54 Å crystal"), mark("PDB · 1CRN (Crambin)"), "https://www.rcsb.org/structure/1CRN"),
        ];
        const UNIPROT_ENTRIES: [(&str, &str, &str, &str, &str); 3] = [
            ("BRCA1", "BRCA1", mark("DNA double-strand break repair"), mark("UniProt · BRCA1"), "https://www.uniprot.org/uniprotkb?query=BRCA1"),
            ("TP53", "TP53", mark("Guardian of the genome"), mark("UniProt · TP53"), "https://www.uniprot.org/uniprotkb?query=TP53"),
            ("Cas9", "CRISPR Cas9", mark("RNA-guided endonuclease"), mark("UniProt · CRISPR Cas9"), "https://www.uniprot.org/uniprotkb?query=Cas9"),
        ];

        let af_col = bio_tab_color(2, t.dark); // Indigo
        let pdb_col = bio_tab_color(3, t.dark); // Emerald
        let up_col = bio_tab_color(6, t.dark); // Amber
        let fmt_col = bio_tab_color(0, t.dark); // Teal
        let arrow = if ui.state.rtl { "←" } else { "→" };

        let mut pick_af: Option<&str> = None;
        let mut pick_pdb: Option<&str> = None;
        let mut pick_up: Option<&str> = None;
        let mut goto_structure = false;

        let consumed = if compact {
            // One quiet row: predicted structures, measured ones, then searches.
            let chips: Vec<(u8, &str, String, &str)> = AF_ENTRIES
                .iter()
                .map(|(a, _, _, l, u)| (0, *a, tr(l), *u))
                .chain(PDB_ENTRIES.iter().map(|(a, _, _, l, u)| (1, *a, tr(l), *u)))
                .chain(UNIPROT_ENTRIES.iter().map(|(a, _, _, l, u)| (2, *a, tr(l), *u)))
                .collect();
            let widths: Vec<f32> = chips.iter().map(|c| ui.text_width(&c.2, 11.5, Font::Medium) + 20.0).collect();
            let total = widths.iter().sum::<f32>() + (chips.len() - 1) as f32 * 6.0;
            crate::components::hstrip(ui, id("bio-compact"), Rect::new(area.x, area.y, area.w, 26.0), total, t.page, |ui, sr, sx| {
                let mut hx = 0.0f32;
                for ((kind, acc, label, url), w) in chips.iter().zip(&widths) {
                    let cr = ui.at(sr, hx - sx, *w, sr.y + 1.0, 24.0);
                    let hov = ui.hover(cr);
                    ui.canvas.fill_round_rect(cr, 7.0, if hov { t.wash } else { t.surface });
                    ui.label_center(cr, label, 11.5, Font::Medium, if hov { t.ink } else { t.ink2 });
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                        ui.tooltip(cr, url.to_string());
                    }
                    if ui.clicked(cr) {
                        match kind {
                            0 => pick_af = Some(acc),
                            1 => pick_pdb = Some(acc),
                            _ => pick_up = Some(acc),
                        }
                    }
                    hx += *w + 6.0;
                }
            });
            28.0
        } else {
            // Full premium 3-column scientific database & local-formats dashboard (scrollable when compact).
            let gap = 14.0;
            let cols = if area.w >= 760.0 { 3usize } else if area.w >= 480.0 { 2 } else { 1 };
            let col_w = ((area.w - (cols - 1) as f32 * gap - 8.0) / cols as f32).max(200.0);
            let card_h = 338.0;

            ui.scroll(id("bio-db-hub-scroll"), area, |ui, a| {
                let row_r = Rect::new(a.x, a.y, (a.w - 8.0).max(200.0), card_h);
                let col_rects: [Rect; 3] = std::array::from_fn(|idx| {
                    if cols == 3 {
                        ui.at(row_r, idx as f32 * (col_w + gap), col_w, a.y, card_h)
                    } else if cols == 2 {
                        let r_y = a.y + (idx / 2) as f32 * (card_h + gap);
                        let rr = Rect::new(a.x, r_y, row_r.w, card_h);
                        ui.at(rr, (idx % 2) as f32 * (col_w + gap), col_w, r_y, card_h)
                    } else {
                        Rect::new(a.x, a.y + idx as f32 * (card_h + gap), row_r.w, card_h)
                    }
                });
                let [c1, c2, c3] = col_rects;

                // Helper closure to draw a database card header with bespoke vector icon + source badge.
                let draw_db_head = |ui: &mut Ui, card: Rect, kind: u8, title: &str, badge: &str, col: Color| {
                    ui.card(card);
                    let hdr = Rect::new(card.x + 1.0, card.y + 1.0, card.w - 2.0, 52.0);
                    ui.canvas.fill_round_rect(hdr, 9.0, col.with_alpha(if t.dark { 0.14 } else { 0.06 }));
                    let ic = ui.at(card, 12.0, 30.0, card.y + 12.0, 30.0);
                    ui.canvas.fill_round_rect(ic, 8.0, col.with_alpha(if t.dark { 0.25 } else { 0.14 }));
                    draw_bio_db_icon(ui.canvas, ic.inset(5.0), kind, col);
                    let bw = ui.text_width(badge, 9.5, Font::Bold) + 14.0;
                    let tw = (card.w - 52.0 - bw - 14.0).max(60.0);
                    ui.label(ui.at(card, 50.0, tw, card.y + 17.0, 18.0), title, 12.5, Font::Bold, t.ink);
                    let br = ui.at(card, card.w - bw - 12.0, bw, card.y + 17.0, 18.0);
                    ui.canvas.fill_round_rect(br, 5.0, col.with_alpha(if t.dark { 0.24 } else { 0.12 }));
                    ui.label_center(br, badge, 9.5, Font::Bold, col);
                    ui.canvas.line(card.x + 12.0, card.y + 53.0, card.right() - 12.0, card.y + 53.0, 1.0, t.border.with_alpha(0.55));
                };

                // Helper closure to draw an interactive database entry row.
                let draw_db_row = |ui: &mut Ui, card: Rect, ry: f32, rh: f32, acc: &str, title: &str, role: &str, url: &str, col: Color| -> bool {
                    let row = Rect::new(card.x + 10.0, ry, card.w - 20.0, rh);
                    let hov = ui.hover(row);
                    ui.canvas.fill_round_rect(
                        row,
                        8.0,
                        if hov { col.with_alpha(if t.dark { 0.18 } else { 0.09 }) } else { t.wash.with_alpha(if t.dark { 0.35 } else { 0.45 }) },
                    );
                    ui.canvas.stroke_round_rect(
                        row,
                        8.0,
                        if hov { 1.2 } else { 1.0 },
                        if hov { col.with_alpha(0.65) } else { t.border.with_alpha(0.45) },
                    );
                    let acc_w = (ui.text_width(acc, 10.0, Font::Mono) + 12.0).clamp(48.0, 68.0);
                    let acc_r = ui.at(row, 9.0, acc_w, row.y + (rh - 20.0) * 0.5, 20.0);
                    ui.canvas.fill_round_rect(acc_r, 5.0, col.with_alpha(if t.dark { 0.24 } else { 0.13 }));
                    ui.label_center(acc_r, acc, 10.0, Font::Mono, col);

                    let tx = 9.0 + acc_w + 10.0;
                    let tw = (row.w - tx - 26.0).max(40.0);
                    let top_off = if rh >= 46.0 { 7.0 } else { 5.0 };
                    ui.label(ui.at(row, tx, tw, row.y + top_off, 16.0), title, 11.5, Font::Bold, if hov { col } else { t.ink });
                    ui.label(ui.at(row, tx, tw, row.y + top_off + 17.0, 15.0), role, 10.0, Font::Regular, t.muted);
                    ui.label_center(ui.at(row, row.w - 22.0, 16.0, row.y + (rh - 18.0) * 0.5, 18.0), arrow, 11.5, Font::Bold, if hov { col } else { t.muted });
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                        ui.tooltip(row, format!("{title} ({acc}) — {url}"));
                    }
                    ui.clicked(row)
                };

                // Column 1: DeepMind AlphaFold DB (5 rich cards).
                draw_db_head(ui, c1, 0, &tr("DeepMind AlphaFold"), &tr("AI 3-D"), af_col);
                for (i, &(acc, title, role, _, url)) in AF_ENTRIES.iter().enumerate() {
                    if draw_db_row(ui, c1, c1.y + 62.0 + i as f32 * 53.0, 48.0, acc, &tr(title), &tr(role), url, af_col) {
                        pick_af = Some(acc);
                    }
                }

                // Column 2: RCSB PDB Experimental 3-D Structures (4 rich cards + direct lookup shortcut).
                draw_db_head(ui, c2, 1, &tr("RCSB PDB"), &tr("X-Ray / Cryo-EM"), pdb_col);
                for (i, &(pid, title, role, _, url)) in PDB_ENTRIES.iter().enumerate() {
                    if draw_db_row(ui, c2, c2.y + 62.0 + i as f32 * 53.0, 48.0, pid, &tr(title), &tr(role), url, pdb_col) {
                        pick_pdb = Some(pid);
                    }
                }
                let foot_r = Rect::new(c2.x + 10.0, c2.y + 62.0 + 4.0 * 53.0, c2.w - 20.0, 48.0);
                let fhov = ui.hover(foot_r);
                ui.canvas.fill_round_rect(foot_r, 8.0, if fhov { pdb_col.with_alpha(if t.dark { 0.16 } else { 0.08 }) } else { t.surface });
                ui.canvas.stroke_round_rect(foot_r, 8.0, 1.0, pdb_col.with_alpha(if fhov { 0.65 } else { 0.30 }));
                ui.label(ui.at(foot_r, 12.0, foot_r.w - 36.0, foot_r.y + 8.0, 16.0), &tr("Query any PDB or UniProt ID"), 11.5, Font::Bold, pdb_col);
                ui.label(ui.at(foot_r, 12.0, foot_r.w - 36.0, foot_r.y + 25.0, 14.0), &tr("Open 3-D Structure studio & pLDDT viewer"), 10.0, Font::Regular, t.muted);
                ui.label_center(ui.at(foot_r, foot_r.w - 24.0, 16.0, foot_r.y + 15.0, 18.0), arrow, 12.0, Font::Bold, pdb_col);
                if fhov {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(foot_r) {
                    goto_structure = true;
                }

                // Column 3: UniProtKB Ready Searches (top) + Supported Local Formats (bottom).
                let up_h = 210.0;
                let c3_top = Rect::new(c3.x, c3.y, c3.w, up_h);
                draw_db_head(ui, c3_top, 2, &tr("UniProtKB Search"), &tr("Proteins"), up_col);
                for (i, &(q, title, role, _, url)) in UNIPROT_ENTRIES.iter().enumerate() {
                    if draw_db_row(ui, c3_top, c3_top.y + 60.0 + i as f32 * 48.0, 43.0, q, title, &tr(role), url, up_col) {
                        pick_up = Some(q);
                    }
                }

                let c3_bot = Rect::new(c3.x, c3.y + up_h + 12.0, c3.w, card_h - up_h - 12.0);
                ui.card(c3_bot);
                let fic = ui.at(c3_bot, 12.0, 22.0, c3_bot.y + 11.0, 22.0);
                ui.canvas.fill_round_rect(fic, 6.0, fmt_col.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                draw_bio_db_icon(ui.canvas, fic.inset(4.0), 3, fmt_col);
                ui.label(ui.at(c3_bot, 40.0, (c3_bot.w - 52.0).max(40.0), c3_bot.y + 13.0, 17.0), &tr("Supported Local Formats"), 11.5, Font::Bold, t.ink);
                const FMTS: [(&str, u8); 8] = [
                    ("FASTA/Q", 1), ("SAM/BAM", 6), ("VCF/BCF", 5), ("PDB/mmCIF", 2),
                    ("GFF/BED", 6), ("Newick", 3), ("h5ad", 4), ("mzML", 0),
                ];
                let fw = (c3_bot.w - 24.0 - 3.0 * 6.0) / 4.0;
                for (idx, &(flbl, cidx)) in FMTS.iter().enumerate() {
                    let row_i = idx / 4;
                    let col_i = idx % 4;
                    let fc = bio_tab_color(cidx as usize, t.dark);
                    let fr = ui.at(Rect::new(c3_bot.x + 12.0, c3_bot.y + 42.0 + row_i as f32 * 34.0, c3_bot.w - 24.0, 28.0), col_i as f32 * (fw + 6.0), fw, c3_bot.y + 42.0 + row_i as f32 * 34.0, 28.0);
                    ui.canvas.fill_round_rect(fr, 6.5, fc.with_alpha(if t.dark { 0.18 } else { 0.09 }));
                    ui.canvas.stroke_round_rect(fr, 6.5, 1.0, fc.with_alpha(0.32));
                    ui.label_center(fr, flbl, 9.5, Font::Bold, fc);
                }

                let rows_n = if cols == 3 { 1 } else if cols == 2 { 2 } else { 3 };
                rows_n as f32 * (card_h + gap)
            });
            area.h
        };

        if goto_structure {
            self.tab = 2;
        } else if let Some(acc) = pick_af {
            self.db_query = acc.to_string();
            self.tab = 2;
            self.start_alphafold(acc);
        } else if let Some(pid) = pick_pdb {
            self.db_query = pid.to_string();
            self.tab = 2;
            self.start_pdb(pid, false);
        } else if let Some(q) = pick_up {
            self.db_query = q.to_string();
            self.tab = 2;
            self.start_uniprot(q);
        }
        consumed
    }

    /// Run a bio algorithm and keep it as a recording (one frame per traced step, with the
    /// operation counters), so every run can be replayed here and in Recordings.
    fn run_algo(&mut self, k: usize, inp: &algo::Input) {
        let es = balgo::entries();
        let Some(e) = es.get(k) else { return };
        let run = algo::run(e, inp, 400);
        record_run(&run, &e.name);
        self.algo_pick = k;
        self.algo_input = inp.clone();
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
        self.contact_cache = None;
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
    let trace: Vec<[f64; 3]> = (0..seq.len())
        .map(|i| {
            if i < 11 {
                let t = (100.0 * i as f64).to_radians();
                [2.3 * t.cos(), 2.3 * t.sin(), 1.5 * i as f64]
            } else {
                let t = (100.0 * (i - 11) as f64).to_radians();
                [10.0 + 2.3 * t.cos(), 2.3 * t.sin(), 15.0 - 1.5 * (i - 11) as f64]
            }
        })
        .collect();
    for (i, c) in seq.chars().enumerate() {
        for (name, element, xyz) in idealised_residue(&trace, i, c) {
            s.atoms.push(bio::Atom { serial: s.atoms.len() as u32 + 1, name, res_name: one_to_three(c).into(), chain: "A".into(), res_seq: i as i32 + 1, xyz, b: 20.0, element: element.into(), hetero: false });
        }
    }
    s
}

/// The heavy atoms of residue `i` of a C-alpha trace, at ideal bond lengths: the backbone between
/// its neighbours and the side chain stretched away from the chain. Only for the built-in example,
/// whose title says it is synthetic.
fn idealised_residue(ca: &[[f64; 3]], i: usize, aa: char) -> Vec<(String, &'static str, [f64; 3])> {
    let add = |a: [f64; 3], b: [f64; 3], k: f64| [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
    let sub = |a: [f64; 3], b: [f64; 3]| add(a, b, -1.0);
    let unit = |a: [f64; 3]| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        if l < 1e-9 { [0.0, 1.0, 0.0] } else { a.map(|v| v / l) }
    };
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let p = ca[i];
    let next = if i + 1 < ca.len() { unit(sub(ca[i + 1], p)) } else { unit(sub(p, ca[i - 1])) };
    let prev = if i > 0 { unit(sub(p, ca[i - 1])) } else { next };
    let turn = sub(prev, next);
    let out = if turn.iter().map(|v| v * v).sum::<f64>() < 1e-6 { unit(cross(prev, [0.31, 0.95, 0.1])) } else { unit(turn) };
    let side = unit(cross(prev, next).map(|v| if v == 0.0 { 1e-6 } else { v }));
    let c = add(add(p, next, 1.25), out, -0.75);
    let mut atoms = vec![("N".to_string(), "N", add(add(p, prev, -1.2), out, -0.7)), ("CA".to_string(), "C", p), ("C".to_string(), "C", c), ("O".to_string(), "O", add(c, side, 1.23))];
    // (atoms after CA in a zigzag, two atoms the end forks into, a ring at the end)
    let (chain, fork, ring): (&[&str], &[&str], &[&str]) = match aa {
        'G' => (&[], &[], &[]),
        'A' => (&["C"], &[], &[]),
        'S' => (&["C", "O"], &[], &[]),
        'C' => (&["C", "S"], &[], &[]),
        'T' => (&["C"], &["O", "C"], &[]),
        'V' => (&["C"], &["C", "C"], &[]),
        'L' => (&["C", "C"], &["C", "C"], &[]),
        'I' => (&["C", "C", "C"], &[], &[]),
        'M' => (&["C", "C", "S", "C"], &[], &[]),
        'K' => (&["C", "C", "C", "C", "N"], &[], &[]),
        'R' => (&["C", "C", "C", "N", "C"], &["N", "N"], &[]),
        'D' => (&["C", "C"], &["O", "O"], &[]),
        'N' => (&["C", "C"], &["O", "N"], &[]),
        'E' => (&["C", "C", "C"], &["O", "O"], &[]),
        'Q' => (&["C", "C", "C"], &["O", "N"], &[]),
        'F' => (&["C", "C"], &[], &["C", "C", "C", "C", "C"]),
        'Y' => (&["C", "C"], &[], &["C", "C", "C", "C", "C"]),
        'W' => (&["C", "C"], &[], &["C", "N", "C", "C", "C"]),
        'H' => (&["C", "C"], &[], &["N", "C", "N", "C"]),
        _ => (&["C", "C", "C"], &[], &[]),
    };
    let u = unit(add(out.map(|v| v * 0.9), side, -0.44));
    let v = unit(cross(u, prev));
    let w = cross(u, v);
    let mut last = p;
    for (k, e) in chain.iter().enumerate() {
        last = add(add(p, u, 1.25 * (k + 1) as f64), v, if k % 2 == 0 { 0.45 } else { -0.45 });
        atoms.push((if k == 0 { "CB".into() } else { format!("{e}{k}") }, e, last));
    }
    for (k, e) in fork.iter().enumerate() {
        atoms.push((format!("{e}F{k}"), e, add(add(last, u, 0.72), v, if k == 0 { 1.2 } else { -1.2 })));
    }
    if !ring.is_empty() {
        let n = ring.len() + 1;
        let r = 0.7 / (std::f64::consts::PI / n as f64).sin();
        let centre = add(last, u, r);
        for (k, e) in ring.iter().enumerate() {
            let a = (k + 1) as f64 / n as f64 * std::f64::consts::TAU;
            atoms.push((format!("{e}R{k}"), e, add(add(centre, u, -r * a.cos()), w, r * a.sin())));
        }
        if aa == 'Y' {
            atoms.push(("OH".into(), "O", add(centre, u, r + 1.36)));
        }
    }
    atoms
}

fn one_to_three(c: char) -> &'static str {
    const T: &str = "ALA:A ARG:R ASN:N ASP:D CYS:C GLN:Q GLU:E GLY:G HIS:H ILE:I LEU:L LYS:K MET:M PHE:F PRO:P SER:S THR:T TRP:W TYR:Y VAL:V";
    T.split(' ').find(|p| p.ends_with(c)).map(|p| &p[..3]).unwrap_or("UNK")
}

fn heat(t: &modeldive_ui::Theme, v: f32) -> Color {
    t.surface.mix(t.series_strong, v.clamp(0.0, 1.0))
}

/// The first letters of the alpha and beta chains of human haemoglobin: two proteins with one
/// ancestor, so the alignment has something to show.
const EXAMPLE_A: &str = "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHF";
const EXAMPLE_B: &str = "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESF";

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

/// The families the algorithms are shown in, each with the sign of its cards.
const ALGO_GROUPS: [(&str, Sign); 8] = [
    (mark("Alignment"), Sign::Table),
    (mark("Search"), Sign::Letters),
    (mark("Reads"), Sign::Reads),
    (mark("Trees"), Sign::Tree),
    (mark("hidden Markov models"), Sign::States),
    (mark("RNA secondary structure"), Sign::Chain),
    (mark("Structure"), Sign::Orbit),
    (mark("Clusters"), Sign::Dots),
];

/// The family of an algorithm, by its id.
fn algo_group(aid: &str) -> usize {
    let has = |words: &[&str]| words.iter().any(|w| aid.contains(w));
    if has(&["wunsch", "waterman", "gotoh", "banded", "msa"]) {
        0
    } else if has(&["kmer", "fm_index", "blast", "gibbs"]) {
        1
    } else if has(&["seed_extend", "de_bruijn", "olc", "variant"]) {
        2
    } else if has(&["upgma", "neighbor", "phylogeny"]) {
        3
    } else if has(&["viterbi", "hmm", "forward"]) {
        4
    } else if has(&["nussinov", "zuker"]) {
        5
    } else if has(&["single_cell", "leiden"]) {
        7
    } else {
        6
    }
}

/// The colour of a family's cards and of what its picture marks.
fn algo_tint(group: usize, dark: bool) -> Color {
    let c = [(0x4f46e5, 0x818cf8), (0x0891b2, 0x22d3ee), (0x2563eb, 0x60a5fa), (0x059669, 0x34d399), (0x7c3aed, 0xa78bfa), (0xdb2777, 0xf472b6), (0xd97706, 0xfbbf24), (0xe11d48, 0xfb7185)][group.min(7)];
    Color::hex(if dark { c.1 } else { c.0 })
}

/// A name with its first letter as a capital (a family's name comes from running text).
fn capital(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// Seconds a step of an algorithm stays, at the three speeds.
const ALGO_SECS: [f64; 3] = [2.8, 1.5, 0.6];

impl Bio {
    /// The Algorithms tab: the families as pills, the algorithms of the open one as cards with a
    /// moving sign, and the chosen one's picture as the page, replaying by itself.
    fn draw_algorithms(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        use crate::lang::tr_dyn;
        let t = ui.theme.clone();
        let now = ui.input.time;
        let es = balgo::entries();
        let open = self.algo_group.unwrap_or_else(|| es.get(self.algo_pick).map_or(0, |e| algo_group(&e.id))).min(ALGO_GROUPS.len() - 1);
        let (mut x, mut y) = (0.0f32, r.y);
        for (g, (name, _)) in ALGO_GROUPS.iter().enumerate() {
            let head = capital(&tr_dyn(name));
            let w = sc::pill_width(ui, &head).min(r.w);
            if x + w > r.w && x > 0.0 {
                x = 0.0;
                y += 32.0;
            }
            if sc::pill(ui, ui.at(r, x, w, y + 2.0, 28.0), &head, g == open) {
                self.algo_group = Some(g);
                self.algo_scroll = 0.0;
            }
            x += w + 4.0;
        }
        y += 38.0;
        x = 0.0;
        let tint = algo_tint(open, t.dark);
        let mut chosen: Option<usize> = None;
        let about_of = |e: &algo::Entry| if crate::lang::code() == "en" { format!("{} {}", e.about[0], e.about[1]) } else { tr_dyn(&e.about[0]) };
        let cards: Vec<(usize, String, f32)> = es
            .iter()
            .enumerate()
            .filter(|(_, e)| algo_group(&e.id) == open)
            .map(|(k, e)| {
                let l = super::f3d::short(&tr_dyn(&e.name), 32);
                let w = sc::card_width(ui, &l).min(r.w);
                (k, l, w)
            })
            .collect();
        // The cards wrap like words while the picture keeps its room; when it would not, they
        // stand in one row that scrolls sideways.
        let rows = cards.iter().fold((1usize, 0.0f32), |(rows, x), c| if x + c.2 > r.w && x > 0.0 { (rows + 1, c.2 + 6.0) } else { (rows, x + c.2 + 6.0) }).0;
        let one_row = rows > 1 && r.bottom() - y - rows as f32 * 42.0 - 46.0 < 250.0;
        let strip = Rect::new(r.x, y - 2.0, r.w, 40.0);
        let long: f32 = cards.iter().map(|c| c.2 + 6.0).sum::<f32>() - 6.0;
        if one_row {
            let most = (long + 30.0 - r.w).max(0.0);
            if ui.hover(strip) {
                let (dx, dy) = ui.input.scroll;
                let d = if dx.abs() > dy.abs() { dx } else { dy };
                self.algo_scroll -= d;
            }
            // The one shown is brought into sight when it changes.
            if self.algo_seen != self.algo_pick {
                self.algo_seen = self.algo_pick;
                let mut at = 0.0;
                for c in &cards {
                    if c.0 == self.algo_pick {
                        self.algo_scroll = self.algo_scroll.clamp((at + c.2 + 30.0 - r.w).max(0.0), at);
                    }
                    at += c.2 + 6.0;
                }
            }
            self.algo_scroll = self.algo_scroll.clamp(0.0, most);
            ui.canvas.push_clip(strip);
            x = -self.algo_scroll;
        } else {
            self.algo_seen = self.algo_pick;
        }
        for (k, l, w) in &cards {
            let (k, w) = (*k, *w);
            if !one_row && x + w > r.w && x > 0.0 {
                x = 0.0;
                y += 42.0;
            }
            if one_row && (x + w < 0.0 || x > r.w) {
                x += w + 6.0;
                continue;
            }
            let e = &es[k];
            let tip = format!("{} · {}\n{}", tr_dyn(&e.name), tr_dyn(&e.problem), about_of(e));
            let b = ui.at(r, x, w, y, 36.0);
            let inside = !one_row || strip.contains(ui.input.mouse.0, ui.input.mouse.1);
            if sc::card(ui, b, l, ALGO_GROUPS[open].1, tint, k == self.algo_pick, &tip) && inside {
                chosen = Some(k);
            }
            x += w + 6.0;
        }
        if one_row {
            ui.canvas.pop_clip();
            // More of them lie past the edge: an arrow there says so and brings them.
            if self.algo_scroll < long + 30.0 - r.w - 1.0 {
                let more = ui.at(r, r.w - 26.0, 26.0, y + 4.0, 28.0);
                ui.canvas.fill_round_rect(more, 14.0, t.ink.with_alpha(0.88));
                ui.label_center(more, if ui.state.rtl { "‹" } else { "›" }, 15.0, Font::Bold, t.page);
                if ui.hover(more) {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(more) {
                    self.algo_scroll += (r.w * 0.6).max(120.0);
                    chosen = None;
                }
            }
        }
        y += 44.0;
        // A choice plays by itself from its first step; so does the first one shown.
        if chosen.is_some() || (self.algo_out.is_none() && self.algo_pick < es.len()) {
            self.run_algo(chosen.unwrap_or(self.algo_pick), &algo::Input::default());
            if self.algo_player.play(now) {
                self.replay = Some(0);
            }
        }
        let bar_h = 40.0;
        let area = Rect::new(r.x, y, r.w, (r.bottom() - y - bar_h - 4.0).max(96.0));
        sc::ground(ui, area);
        let (Some(e), Some(run)) = (es.get(self.algo_pick), &self.algo_out) else { return };
        let tint = algo_tint(algo_group(&e.id), t.dark);
        let ns = run.steps.len();
        let mut cur = self.replay.unwrap_or(ns.saturating_sub(1)).min(ns.saturating_sub(1));
        let shown = cur;
        let about = about_of(e);
        // One sentence of what the step does; the rest of the words on hover.
        let (say, full) = match (&run.out, run.steps.get(cur)) {
            (Err(why), _) => (format!("⚠ {why}"), String::new()),
            (_, Some(st)) => (capital(&sc::one_sentence(&st.note)), format!("{}\n{about}", st.note)),
            _ => (sc::one_sentence(&about), about.clone()),
        };
        // In a low window the sentence sits closer to the edge, so the picture keeps some room.
        let low = area.h < 190.0;
        let pic = area.pad(18.0, 44.0, 18.0, if low { 50.0 } else { 74.0 });
        if ctx.settings.equations {
            use super::eqflow::{algos, Opts};
            let input = &self.algo_input;
            let o = Opts { view: "Bioinformatics", knobs: Vec::new(), status: trf("Step {} of {}", &[&(cur + 1), &ns]), live: false, action: "equations" };
            ctx.eq.show(ui, area.pad(12.0, 44.0, 12.0, 10.0), "biology", format!("algo:{}:{cur}:{}", e.id, run.counters.total()), &o, || {
                let now = algos::Now::of(e, input, run, cur, super::algorithms::size_of(e, input));
                Box::new(move || Ok(algos::stages(&now)))
            });
        } else {
            if let Some(st) = run.steps.get(cur) {
                show::frame(ui, pic, &st.frame, &self.algo_input, self.algo_player.within(now, ALGO_SECS), tint);
            }
            sc::caption(ui, area, &say, &full, if low { 6.0 } else { 12.0 });
        }
        // Where you are, and at most three figures of the result; everything else on hover.
        let rows = run.out.as_ref().map(|j| crate::components::readout::rows(j, true)).unwrap_or_default();
        let mut all: Vec<String> = rows.iter().map(|x| format!("{}{} {}", "  ".repeat(x.depth), x.key, x.text).trim_end().to_string()).collect();
        all.push(trf("{} steps · {} operations · {} ms", &[&ns, &run.counters.total(), &format!("{:.2}", run.ms)]));
        let all = all.join("\n");
        let place = if ns > 0 { format!("{} · {}", tr_dyn(&e.name), trf("Step {} of {}", &[&(cur + 1), &ns])) } else { tr_dyn(&e.name) };
        let mut chips = vec![(place, Some(tint), format!("{}\n{about}", tr_dyn(&e.problem)))];
        chips.extend(rows.iter().filter(|x| x.depth == 0 && !x.key.is_empty() && !x.text.is_empty() && x.key.chars().count() + x.text.chars().count() <= 24).take(3).map(|x| (format!("{} {}", x.key, x.text), None, all.clone())));
        if chips.len() == 1 {
            chips.push((trf("{} steps", &[&ns]), None, all.clone()));
        }
        sc::chips(ui, area, 10.0, &chips);
        let tip = |i: usize| run.steps.get(i).map(|s| sc::one_sentence(&s.note)).unwrap_or_default();
        self.algo_player.bar(ui, Rect::new(r.x, area.bottom() + 4.0, r.w, bar_h), id("bio-algo-bar"), &mut cur, ns, ALGO_SECS, tint, &tip);
        if cur != shown {
            self.replay = Some(cur);
        }
    }
}

/// Seconds one fortieth of a tree's growth takes.
const TREE_SECS: [f64; 3] = [0.12, 0.06, 0.025];

/// Seconds one step of the alignment's play stays (a diagonal of the table, a column read back).
const ALN_SECS: [f64; 3] = [0.14, 0.07, 0.03];

impl Bio {
    /// The Alignment tab's picture: the aligned letters first, and under them the table they were
    /// read from. It plays by itself: the table fills from its corner, then the path is read
    /// back from the last cell and the letters appear with it.
    fn draw_alignment(&mut self, ui: &mut Ui, r: Rect) {
        let Some(a) = &self.aln else { return };
        let t = ui.theme.clone();
        let now = ui.input.time;
        let tint = bio_tab_color(1, t.dark);
        let (la, lb): (Vec<char>, Vec<char>) = (a.a.chars().collect(), a.b.chars().collect());
        let ncol = la.len().min(lb.len());
        if ncol == 0 {
            return;
        }
        let (n, m) = (self.dp.len(), self.dp.first().map_or(0, Vec::len));
        let fill = (n + m).max(2) - 1;
        let total = fill + ncol;
        if std::mem::take(&mut self.aln_fresh) {
            self.aln_step = if self.aln_player.play(now) { 0 } else { usize::MAX };
        }
        let mut step = self.aln_step.min(total - 1);
        let pos = step as f32 + self.aln_player.within(now, ALN_SECS);
        let read = (pos - fill as f32 + 1.0).clamp(0.0, ncol as f32);
        let bar_h = 40.0;
        // The letters: columns run left to right (sequences read that way in every language) and
        // wrap like text; dragging across them brushes a range, linked to the table below.
        let cw = ui.text_width("M", 15.0, Font::Mono).max(7.0) + 12.0;
        let per = (((r.w - 28.0) / cw).floor().max(1.0) as usize).min(ncol);
        let line_h = 84.0;
        let fit = (((r.h - bar_h) * 0.5 - 46.0) / line_h).floor().clamp(1.0, 4.0) as usize;
        let shown = ncol.div_ceil(per).clamp(1, fit);
        let card = Rect::new(r.x, r.y, r.w, 44.0 + shown as f32 * line_h);
        sc::ground(ui, card);
        let strip = Rect::new(card.x + (card.w - cw * per as f32) / 2.0, card.y + 46.0, cw * per as f32, shown as f32 * line_h - 10.0);
        let (mx, my) = ui.input.mouse;
        let col_at = |x: f32, y: f32| {
            let row = (((y - strip.y) / line_h).floor().max(0.0) as usize).min(shown - 1);
            (row * per + (((x - strip.x) / cw).floor().max(0.0) as usize).min(per - 1)).min(ncol - 1)
        };
        if ui.input.pressed && ui.hover(strip) {
            self.brush_anchor = Some(col_at(mx, my));
            self.brush = Some((col_at(mx, my), col_at(mx, my)));
        }
        if let Some(k0) = self.brush_anchor {
            let k1 = col_at(mx, my);
            self.brush = Some((k0.min(k1), k0.max(k1)));
            if ui.input.released || !ui.input.down {
                self.brush_anchor = None;
            }
        }
        for c in 0..ncol.min(shown * per) {
            let (cx, cy) = (strip.x + (c % per) as f32 * cw, strip.y + (c / per) as f32 * line_h);
            if self.brush.is_some_and(|(c0, c1)| c >= c0 && c <= c1) {
                ui.canvas.fill_rect(Rect::new(cx - 1.5, cy - 4.0, cw, 74.0), tint.with_alpha(if t.dark { 0.30 } else { 0.16 }));
            }
            // A column is there once the path has been read back as far as it.
            let there = (read - (ncol - 1 - c) as f32).clamp(0.0, 1.0);
            for (ch, dy) in [(la[c], 0.0), (lb[c], 42.0)] {
                let cell = Rect::new(cx, cy + dy, cw - 3.0, 24.0);
                if there <= 0.0 {
                    ui.canvas.fill_round_rect(cell, 5.5, t.inset.with_alpha(0.7));
                    continue;
                }
                let bc = bio_base_color(ch, t.dark);
                ui.canvas.fill_round_rect(cell, 5.5, bc.with_alpha(there * if t.dark { 0.26 } else { 0.14 }));
                ui.label_center(cell, &ch.to_string(), 14.0, Font::Bold, bc.with_alpha(there));
            }
            if there > 0.0 {
                let (x, y) = (cx + (cw - 3.0) / 2.0, cy + 33.0);
                if la[c] == lb[c] {
                    // Equal letters are joined by a line, swapped ones by a dot; a gap by nothing.
                    ui.canvas.line(x, y - 6.0 * there, x, y + 6.0 * there, 2.4, t.good);
                } else if la[c] != '-' && lb[c] != '-' {
                    ui.canvas.fill_circle(x, y, 2.2, t.muted.with_alpha(there));
                }
            }
        }
        // What came of it, as chips; the sentence that says it all on hover.
        let same = la.iter().zip(&lb).filter(|(x, y)| x == y && **x != '-').count();
        let gaps = la.iter().zip(&lb).filter(|(x, y)| **x == '-' || **y == '-').count();
        let legend = tr("A line joins equal letters, a dot joins letters that were swapped, a dash is a letter that was lost or gained. Drag across the letters to follow them in the table.");
        let all = format!("{}\n{legend}", trf("{} of {} columns hold the same letter ({}%), {} are gaps · score {}", &[&same, &ncol, &(100 * same / ncol), &gaps, &a.score]));
        let mut chips = Vec::new();
        if self.a == EXAMPLE_A && self.b == EXAMPLE_B {
            chips.push((tr("Example"), Some(t.warning), String::new()));
        }
        chips.push((format!("{} {}%", tr("Identity"), crate::lang::digits(&(100 * same / ncol).to_string())), Some(tint), all.clone()));
        chips.push((capital(&trf("score {}", &[&a.score])), None, all.clone()));
        sc::chips(ui, card, 10.0, &chips);
        // The table, with the path as far as it has been read (or the brushed part of it).
        let path = &a.path;
        let back = (read.floor() as usize).min(path.len().saturating_sub(1));
        let hi: Vec<(usize, usize)> = match self.brush {
            Some((c0, c1)) => path.iter().skip(1).enumerate().filter(|(k, _)| *k >= c0 && *k <= c1).map(|(_, p)| *p).collect(),
            None if read > 0.0 => path[path.len() - 1 - back..].to_vec(),
            None => Vec::new(),
        };
        let note = match self.brush {
            Some((c0, c1)) => {
                let idn = la.iter().zip(&lb).skip(c0).take(c1 - c0 + 1).filter(|(x, y)| x == y && **x != '-').count();
                trf("Columns {}–{} brushed: {} identical", &[&(c0 + 1), &(c1 + 1), &idn])
            }
            None => String::new(),
        };
        let how = trf("Each cell holds the best score for lining up the start of one sequence with the start of the other. It is filled from the corner: an equal pair adds {}, a swapped pair adds {}, a gap adds {}. The marked path, read back from the last cell, is the alignment above (Needleman–Wunsch).", &[&self.aln_match, &self.aln_mismatch, &self.aln_gap]);
        let stage = Rect::new(r.x, card.bottom() + 8.0, r.w, r.bottom() - card.bottom() - 8.0 - bar_h - 4.0);
        if stage.h >= 60.0 {
            sc::ground(ui, stage);
            let cap = if note.is_empty() { sc::caption(ui, stage, &sc::one_sentence(&how), &format!("{how}\n{legend}"), 8.0) } else { sc::caption(ui, stage, &note, "", 8.0) };
            let pic = Rect::new(stage.x + 14.0, stage.y + 12.0, stage.w - 28.0, cap.y - stage.y - 22.0);
            if pic.h >= 40.0 && n > 0 && m > 0 {
                let dp = &self.dp;
                let at = |i: usize, j: usize| dp.get(i).and_then(|row| row.get(j)).copied().unwrap_or(0.0);
                let k = if self.brush.is_some() { 1.0 } else { read.fract() };
                show::table(ui, pic, &show::Table { rows: n, cols: m, at: &at, lit: &hi, k, accent: t.critical, front: Some(pos), square: false, cell: 24.0 });
            }
        }
        let tip = |i: usize| trf("Step {} of {}", &[&(i + 1), &total]);
        self.aln_player.bar(ui, Rect::new(r.x, r.bottom() - bar_h, r.w, bar_h), id("bio-aln-bar"), &mut step, total, ALN_SECS, tint, &tip);
        self.aln_step = step;
    }
}

/// Draw a flattened square contact matrix (`n × n`, downsampled to ≤96×96 for large proteins).
fn draw_matrix_flat(ui: &mut Ui, r: Rect, n: usize, flat: &[f32], pick: Option<usize>) {
    let t = ui.theme.clone();
    if n == 0 || flat.len() < n * n {
        return;
    }
    let grid = n.min(96);
    let side = r.w.min(r.h).max(40.0);
    let s = side / grid as f32;
    let (lo, hi_v) = flat.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, &x| (a.0.min(x), a.1.max(x)));
    let span = (hi_v - lo).max(1e-6);
    for gi in 0..grid {
        let i = gi * n / grid;
        let row_off = i * n;
        for gj in 0..grid {
            let j = gj * n / grid;
            let v = flat[row_off + j];
            ui.canvas.fill_rect(Rect::new(r.x + gj as f32 * s, r.y + gi as f32 * s, (s - 0.4).max(0.5), (s - 0.4).max(0.5)), heat(&t, (v - lo) / span));
        }
    }
    if let Some(p) = pick.filter(|&p| p < n) {
        let frac = p as f32 / n as f32 * side;
        ui.canvas.line(r.x, r.y + frac, r.x + side, r.y + frac, 1.5, t.critical);
        ui.canvas.line(r.x + frac, r.y, r.x + frac, r.y + side, 1.5, t.critical);
    }
    ui.canvas.stroke_round_rect(Rect::new(r.x, r.y, side, side), 0.0, 1.0, t.border);
}

/// AlphaFold Predicted Aligned Error (PAE) matrix: 0 Å = deep green (#00763C), ≥30 Å = surface/white.
/// Downsamples cleanly to ≤ 96×96 grid cells so full-length human proteins render at 60+ fps.
fn draw_pae_matrix(ui: &mut Ui, r: Rect, pae: &bio_db::PaeMatrix, pick: Option<usize>) {
    let t = ui.theme.clone();
    let n = pae.values.len();
    if n == 0 {
        return;
    }
    let grid = n.min(96);
    let side = r.w.min(r.h).max(40.0);
    let s = side / grid as f32;
    let max_e = pae.max_pae.max(30.0) as f32;
    let low_col = Color::rgb(0, 118, 60);
    let high_col = t.surface.mix(Color::WHITE, 0.35);
    for gi in 0..grid {
        let i = gi * n / grid;
        for gj in 0..grid {
            let j = gj * n / grid;
            let v = (pae.values[i].get(j).copied().unwrap_or(max_e as f64) as f32 / max_e).clamp(0.0, 1.0);
            let col = low_col.mix(high_col, v);
            ui.canvas.fill_rect(Rect::new(r.x + gj as f32 * s, r.y + gi as f32 * s, s + 0.5, s + 0.5), col);
        }
    }
    if let Some(p) = pick.filter(|&p| p < n) {
        let frac = p as f32 / n as f32 * side;
        ui.canvas.line(r.x, r.y + frac, r.x + side, r.y + frac, 1.5, t.critical);
        ui.canvas.line(r.x + frac, r.y, r.x + frac, r.y + side, 1.5, t.critical);
    }
    ui.canvas.stroke_round_rect(Rect::new(r.x, r.y, side, side), 0.0, 1.0, t.border);
}

/// DeepMind AlphaFold 4-band pLDDT confidence breakdown bar.
fn draw_plddt_bar(ui: &mut Ui, r: Rect, rep: &bio4::PlddtReport) {
    let bands = [
        (rep.frac_very_high as f32, Color::rgb(0, 83, 214)),
        (rep.frac_confident as f32, Color::rgb(101, 203, 243)),
        (rep.frac_low as f32, Color::rgb(255, 219, 19)),
        (rep.frac_very_low as f32, Color::rgb(255, 125, 69)),
    ];
    let mut x = r.x;
    for (frac, col) in bands {
        let w = (r.w * frac.clamp(0.0, 1.0)).max(0.0);
        if w > 0.5 {
            ui.canvas.fill_rect(Rect::new(x, r.y, w, r.h), col);
            x += w;
        }
    }
    ui.canvas.stroke_round_rect(r, 2.0, 1.0, ui.theme.border);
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
        ui.label(Rect::new((xm(*m) - w / 2.0).clamp(pl.x, (pl.right() - w).max(pl.x)), pl.bottom() - (*i / imax) as f32 * pl.h - 14.0, w, 12.0), &lab, 10.0, Font::Regular, t.ink2);
    }
    for k in 0..5 {
        let m = m0 + (m1 - m0) * k as f64 / 4.0;
        let lab = format!("{m:.0}");
        let w = ui.text_width(&lab, 10.0, Font::Regular) + 2.0;
        ui.label(Rect::new((xm(m) - w / 2.0).clamp(pl.x, (pl.right() - w).max(pl.x)), pl.bottom() + 2.0, w, 12.0), &lab, 10.0, Font::Regular, t.muted);
    }
    pick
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
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.open_job.is_some() || self.af_job.is_some() || self.uniprot_job.is_some() || self.pdb_job.is_some() || self.esm_job.is_some()
    }
    fn undo_depth(&self) -> usize {
        self.stage.undo_depth()
    }
    fn redo_depth(&self) -> usize {
        self.stage.redo_depth()
    }
    fn undo_label(&self) -> Option<String> {
        (self.stage.undo_depth() > 0).then(|| tr("3-D structure edit"))
    }
    fn redo_label(&self) -> Option<String> {
        (self.stage.redo_depth() > 0).then(|| tr("3-D structure edit"))
    }
    fn undo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.stage.undo().then(|| tr("3-D structure edit"))
    }
    fn redo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.stage.redo().then(|| tr("3-D structure edit"))
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(
            std::path::Path::new(&lower).extension().and_then(|s| s.to_str()),
            Some("fa" | "fasta" | "fna" | "faa" | "fq" | "fastq" | "vcf" | "bcf" | "gff" | "gff3" | "gtf" | "bed" | "sam" | "bam" | "cram" | "pdb" | "cif" | "mmcif" | "nwk" | "newick" | "h5ad" | "mzml" | "gz" | "bgz")
        )
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        if self.tab == 5 && std::path::Path::new(path).is_dir() {
            self.esm_path = path.to_string();
        } else {
            self.start_open(path);
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.advanced = ctx.settings.is_advanced();
        self.poll_db_jobs(ui);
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
        let (bar, body) = body.take_top(46.0);
        if let Some(k) = draw_bio_mode_bar(ui, Rect::new(bar.x, bar.y, bar.w, 36.0), self.tab) {
            self.tab = k;
        }
        let body = body.inset(2.0);
        let body = if let Some(e) = &self.error {
            ui.label(Rect::new(body.x, body.y, body.w, 20.0), &format!("⚠ {e}"), 12.5, Font::Regular, t.critical);
            Rect::new(body.x, body.y + 24.0, body.w, (body.h - 24.0).max(40.0))
        } else {
            body
        };
        // The same choice as in Live: the picture, or what it is worked out from.
        let body = if self.has_equations() {
            ctx.eq.switch(ui, Rect::new(body.x, body.y, body.w, 30.0), &mut ctx.settings);
            Rect::new(body.x, body.y + 40.0, body.w, (body.h - 40.0).max(40.0))
        } else {
            body
        };
        if ctx.settings.equations && self.has_equations() && !matches!(self.tab, 1 | 4) {
            self.draw_equations(ui, ctx, body);
            return;
        }
        if self.tab == 7 {
            self.life.draw(ui, ctx, body);
            return;
        }
        match self.tab {
            0 => {
                if self.summary.is_none() && matches!(self.opened, Opened::None) {
                    // Premium Scientific Launchpad Hero Banner with live pure-vector DNA double-helix art.
                    let accent = bio_tab_color(0, t.dark);
                    let hero_h = 124.0;
                    let hero = Rect::new(body.x, body.y, body.w, hero_h);
                    ui.canvas.fill_round_rect(hero, 12.0, t.surface.mix(accent, if t.dark { 0.14 } else { 0.055 }));
                    ui.canvas.stroke_round_rect(hero, 12.0, 1.0, accent.with_alpha(if t.dark { 0.36 } else { 0.24 }));

                    // Trailing glowing DNA double-helix & base-pair molecular illustration.
                    let show_art = hero.w >= 620.0;
                    let art_w = if show_art { (hero.w * 0.30).clamp(170.0, 260.0) } else { 0.0 };
                    if show_art {
                        let art_r = ui.at(hero, hero.w - art_w - 14.0, art_w, hero.y + 10.0, hero.h - 20.0);
                        draw_bio_hero_art(ui.canvas, art_r, accent, bio_tab_color(2, t.dark), t.dark);
                    }

                    // Leading 42x42 machined bio emblem.
                    let ic = ui.at(hero, 18.0, 42.0, hero.y + 18.0, 42.0);
                    ui.canvas.fill_round_rect(ic, 11.0, accent.with_alpha(if t.dark { 0.25 } else { 0.14 }));
                    ui.canvas.stroke_round_rect(ic, 11.0, 1.0, accent.with_alpha(0.42));
                    draw_bio_tab_icon(ui.canvas, ic.inset(9.0), 0, accent);

                    let text_w = (hero.w - 74.0 - art_w - 22.0).max(160.0);
                    ui.label(ui.at(hero, 72.0, text_w, hero.y + 16.0, 22.0), &tr("Start with a file, or with the example"), 15.5, Font::Bold, t.ink);
                    let more = tr("The example fills every tab without the internet. The lists below download from public databases when you press one.");
                    let line = ui.at(hero, 72.0, text_w, hero.y + 40.0, 20.0);
                    ui.label(line, &sc::one_sentence(&more), 12.0, Font::Regular, t.ink2);
                    ui.tooltip(line, more);

                    // Prominent primary + demo CTA row (preserving exact "Open a file…" accessible label).
                    let ol = tr("Open a file…");
                    let bw = ui.button_width(&ol).clamp(112.0, 165.0);
                    if ui.button(ui.at(hero, 72.0, bw, hero.y + 74.0, 32.0), &ol, ButtonKind::Primary) {
                        self.choosing = true;
                        modeldive_ui::request_open(false);
                    }
                    let demo_lbl = tr("Load the example");
                    let dw = ui.button_width(&demo_lbl).clamp(180.0, 275.0);
                    if 72.0 + bw + 10.0 + dw <= hero.w - art_w - 12.0
                        && ui.button(ui.at(hero, 72.0 + bw + 10.0, dw, hero.y + 74.0, 32.0), &demo_lbl, ButtonKind::Normal)
                    {
                        self.load_offline_demo();
                    }
                    if self.busy() {
                        ui.label(ui.at(hero, 72.0 + bw + dw + 22.0, 110.0, hero.y + 81.0, 18.0), &tr("Loading…"), 12.0, Font::Bold, accent);
                    }

                    // 3-Column Premium Scientific Databases & Local Formats Dashboard below Hero.
                    let hub_y = body.y + hero_h + 14.0;
                    let hub_r = Rect::new(body.x, hub_y, body.w, (body.bottom() - hub_y).max(140.0));
                    self.draw_db_starters(ui, hub_r, false);
                } else {
                    let ol = tr("Open a file…");
                    let bw = ui.button_width(&ol);
                    if ui.button(ui.at(body, 0.0, bw, body.y, 32.0), &ol, ButtonKind::Primary) {
                        self.choosing = true;
                        modeldive_ui::request_open(false);
                    }
                    let mut rx = bw + 10.0;
                    let demo_lbl = tr("Load the example");
                    let demo_w = pill_width(ui, &demo_lbl).min((body.w - rx).max(80.0));
                    let mut top_h = 44.0f32;
                    if rx + demo_w <= body.w {
                        if small_pill(ui, ui.at(body, rx, demo_w, body.y + 3.0, 26.0), &demo_lbl, false, Some(&tr("Load a built-in protein structure, DNA alignment and genome browser demo without internet"))) {
                            self.load_offline_demo();
                        }
                        rx += demo_w + 10.0;
                    } else {
                        let dw_full = pill_width(ui, &demo_lbl).min(body.w);
                        if small_pill(ui, ui.at(body, 0.0, dw_full, body.y + 38.0, 26.0), &demo_lbl, false, Some(&tr("Load a built-in protein structure, DNA alignment and genome browser demo without internet"))) {
                            self.load_offline_demo();
                        }
                        top_h = 74.0;
                    }
                    if matches!(self.opened, Opened::Cells(_)) {
                        let l = tr("Open in Datasets 3-D");
                        let w = ui.button_width(&l);
                        if rx + w <= body.w && ui.button(ui.at(body, rx, w, body.y, 32.0), &l, ButtonKind::Normal) {
                            match self.hand_off() {
                                Ok(t) => ctx.go = Some(t),
                                Err(e) => self.error = Some(e),
                            }
                        }
                    }
                    if self.busy() {
                        let load_w = (body.w - rx).max(0.0);
                        if load_w > 60.0 {
                            ui.label(ui.at(body, rx, load_w, body.y + 6.0, 20.0), &tr("Loading…"), 12.0, Font::Medium, t.series);
                        }
                    }
                    let mut y = body.y + top_h;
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
                                show::area(ui, Rect::new(body.x, y, w2, h2), &q.per_base_q, &tr("Mean quality per base"), t.series);
                            }
                            show::area(ui, Rect::new(body.x + if *fq { w2 + 20.0 } else { 0.0 }, y, w2, h2), &q.gc_hist.iter().map(|&x| x as f64).collect::<Vec<_>>(), &tr("GC content per read (%)"), t.palette[2]);
                            let kms = q.top_kmers.iter().take(6).map(|(k, c)| format!("{k} ×{c}")).collect::<Vec<_>>().join("   ");
                            ui.label(Rect::new(body.x, y + h2 + 12.0, body.w, 18.0), &trf("Over-represented 8-mers near read ends (adapter candidates): {}", &[&kms]), 12.0, Font::Regular, t.ink2);
                        }
                        Opened::Sam(s) => {
                            if let Some((name, len)) = s.refs.first() {
                                let cov = bio::coverage(s, name, (*len as usize).min(100_000));
                                show::area(ui, Rect::new(body.x, y, body.w, h2), &cov.iter().map(|&x| x as f64).collect::<Vec<_>>(), &trf("Coverage over {}", &[name]), t.series);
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
                        _ => {}
                    }
                }
            }
            1 => {
                let clear_l = if self.a.is_empty() && self.b.is_empty() { tr("Load example") } else { tr("Clear") };
                let clear_w = ui.button_width(&clear_l);
                let align_w = 96.0;
                let w = ((body.w - align_w - clear_w - 30.0) / 2.0).max(80.0);
                ui.text_field(id("bio-a"), ui.at(body, 0.0, w, body.y, 32.0), &mut self.a, &tr("Sequence A"));
                ui.text_field(id("bio-b"), ui.at(body, w + 10.0, w, body.y, 32.0), &mut self.b, &tr("Sequence B"));
                let al = tr("Align");
                if ui.button(ui.at(body, body.w - align_w - clear_w - 8.0, align_w, body.y, 32.0), &al, ButtonKind::Primary) || (self.aln.is_none() && !self.a.is_empty() && !self.b.is_empty()) {
                    // UTF-8 safe truncation by character count (never panics on multibyte chars).
                    self.a = self.a.chars().take(200).collect();
                    self.b = self.b.chars().take(200).collect();
                    if !self.a.is_empty() && !self.b.is_empty() {
                        self.align();
                    } else {
                        self.aln = None;
                        self.dp.clear();
                    }
                }
                if ui.button(ui.at(body, body.w - clear_w, clear_w, body.y, 32.0), &clear_l, ButtonKind::Ghost) {
                    if self.a.is_empty() && self.b.is_empty() {
                        self.a = EXAMPLE_A.into();
                        self.b = EXAMPLE_B.into();
                        self.align();
                    } else {
                        self.a.clear();
                        self.b.clear();
                        self.aln = None;
                        self.dp.clear();
                        self.brush = None;
                    }
                }
                let mut y = body.y + 42.0;
                if self.advanced {
                    let lbl = tr("Scoring:");
                    let mut sx = ui.text_width(&lbl, 11.5, Font::Medium) + 8.0;
                    ui.label(ui.at(body, 0.0, sx, y + 3.0, 20.0), &lbl, 11.5, Font::Medium, t.muted);
                    let schemes = [
                        (mark("Standard (+1 / -1 / -1)"), 1.0, -1.0, -1.0),
                        (mark("Strict (+2 / -2 / -3)"), 2.0, -2.0, -3.0),
                        (mark("Gap-tolerant (+2 / -1 / -0.5)"), 2.0, -1.0, -0.5),
                    ];
                    let mut re_align = false;
                    for (name, m, mm, g) in schemes {
                        let s_lbl = tr(name);
                        let sw = pill_width(ui, &s_lbl);
                        if sx + sw > body.w {
                            break;
                        }
                        let active = (self.aln_match - m).abs() < 1e-6 && (self.aln_mismatch - mm).abs() < 1e-6 && (self.aln_gap - g).abs() < 1e-6;
                        if small_pill(ui, ui.at(body, sx, sw, y, 24.0), &s_lbl, active, None) {
                            (self.aln_match, self.aln_mismatch, self.aln_gap) = (m, mm, g);
                            re_align = true;
                        }
                        sx += sw + 6.0;
                    }
                    if re_align && !self.a.is_empty() && !self.b.is_empty() {
                        self.align();
                    }
                    y += 32.0;
                }
                if self.aln.is_none() {
                    super::empty(ui, Rect::new(body.x, y, body.w, 160.0), &tr("No sequences yet"), &tr("Paste two DNA, RNA or protein sequences above and press Align, or press Load example."));
                }
                if ctx.settings.equations && self.aln.is_some() {
                    self.draw_equations(ui, ctx, Rect::new(body.x, y, body.w, (body.bottom() - y).max(40.0)));
                } else if self.aln.is_some() {
                    self.draw_alignment(ui, Rect::new(body.x, y, body.w, (body.bottom() - y).max(40.0)));
                }
            }
            2 => {
                // Top native DeepMind AlphaFold DB / UniProtKB / RCSB PDB toolbar + ready database starters.
                let db_bar_h = 68.0;
                let (db_bar, rest_body) = body.take_top(db_bar_h);
                let q_w = (db_bar.w * 0.24).clamp(130.0, 230.0);
                let entered = ui.text_field(id("bio-db-query"), ui.at(db_bar, 0.0, q_w, db_bar.y, 28.0), &mut self.db_query, &tr("UniProt ID, gene or PDB ID"));
                let mut bx = q_w + 8.0;
                let af_l = tr("AlphaFold DB");
                let af_w = ui.button_width(&af_l);
                if bx + af_w <= db_bar.w && (ui.button(ui.at(db_bar, bx, af_w, db_bar.y, 28.0), &af_l, ButtonKind::Primary) || entered) {
                    let q = self.db_query.clone();
                    self.start_alphafold(&q);
                }
                bx += af_w + 6.0;
                let up_l = tr("UniProt search");
                let up_w = ui.button_width(&up_l);
                if bx + up_w <= db_bar.w && ui.button(ui.at(db_bar, bx, up_w, db_bar.y, 28.0), &up_l, ButtonKind::Normal) {
                    let q = self.db_query.clone();
                    self.start_uniprot(&q);
                }
                bx += up_w + 6.0;
                let pdb_l = tr("RCSB PDB");
                let pdb_w = ui.button_width(&pdb_l);
                if bx + pdb_w <= db_bar.w && ui.button(ui.at(db_bar, bx, pdb_w, db_bar.y, 28.0), &pdb_l, ButtonKind::Normal) {
                    let q = self.db_query.clone();
                    self.start_pdb(&q, false);
                }
                bx += pdb_w + 6.0;
                if self.advanced {
                    let cmp_l = tr("Compare PDB");
                    let cmp_w = ui.button_width(&cmp_l);
                    if bx + cmp_w <= db_bar.w && ui.button(ui.at(db_bar, bx, cmp_w, db_bar.y, 28.0), &cmp_l, ButtonKind::Ghost) {
                        let q = self.db_query.clone();
                        self.start_pdb(&q, true);
                    }
                    bx += cmp_w + 6.0;
                    if bx + 20.0 <= db_bar.w {
                        let ir = ui.at(db_bar, bx, 16.0, db_bar.y + 6.0, 16.0);
                        crate::components::help::info_at(ui, ir.x, ir.y, &tr("AlphaFold & PDB Metrics"), || {
                            "### Structure Confidence & Benchmarking\n- **pLDDT (0–100)**: Per-residue local confidence — **>90** Very High (blue), **70–90** Confident (cyan), **50–70** Low (yellow), **<50** Disordered (orange).\n- **PAE (Å)**: Predicted Aligned Error between residue pairs — dark diagonal blocks reveal rigid structural domains.\n- **Compare PDB**: Superposes an experimental RCSB crystal structure to compute `TM-score`, `GDT-TS`, `RMSD`, and `lDDT`.".into()
                        });
                        bx += 24.0;
                    }
                } else {
                    let demo_l = tr("Example");
                    let demo_w = pill_width(ui, &demo_l);
                    if bx + demo_w <= db_bar.w && small_pill(ui, ui.at(db_bar, bx, demo_w, db_bar.y + 2.0, 24.0), &demo_l, false, Some(&tr("Load a built-in protein structure, DNA alignment and genome browser demo without internet"))) {
                        self.load_offline_demo();
                    }
                    bx += demo_w + 6.0;
                }
                if (self.af_job.is_some() || self.uniprot_job.is_some() || self.pdb_job.is_some()) && bx + 50.0 <= db_bar.w {
                    ui.label(ui.at(db_bar, bx, (db_bar.w - bx).max(0.0), db_bar.y + 5.0, 18.0), &tr("Loading…"), 12.0, Font::Regular, t.series);
                }
                // Clickable UniProt hits row, or ready DeepMind AlphaFold / RCSB PDB / UniProtKB database links.
                if !self.uniprot_hits.is_empty() {
                    let mut hx = 0.0f32;
                    let mut picked_acc: Option<String> = None;
                    for h in self.uniprot_hits.iter().take(6) {
                        let tag = if h.gene.is_empty() { format!("{} ({} aa)", h.accession, h.length) } else { format!("{} · {} ({} aa)", h.accession, h.gene, h.length) };
                        let w = ui.button_width(&tag);
                        if hx + w > db_bar.w {
                            break;
                        }
                        if ui.button(ui.at(db_bar, hx, w, db_bar.y + 34.0, 24.0), &tag, ButtonKind::Ghost) {
                            picked_acc = Some(h.accession.clone());
                        }
                        hx += w + 6.0;
                    }
                    if let Some(acc) = picked_acc {
                        self.db_query = acc.clone();
                        self.start_alphafold(&acc);
                    }
                } else {
                    let starters_r = Rect::new(db_bar.x, db_bar.y + 34.0, db_bar.w, (db_bar.h - 34.0).max(28.0));
                    self.draw_db_starters(ui, starters_r, true);
                }
                let s = self.structure_or_demo();
                let (left, right) = ui.lead(rest_body, rest_body.w * 0.58);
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
                // Color mode selector (Chain / pLDDT / Domains).
                let mut cx = bw + bw2 + 16.0;
                for (cm, label) in [
                    (super::bio_mol3d::ColorMode::Chain, mark("Chain")),
                    (super::bio_mol3d::ColorMode::Plddt, mark("pLDDT")),
                    (super::bio_mol3d::ColorMode::Domains, mark("Domains")),
                ] {
                    let l = tr(label);
                    let cw = ui.button_width(&l);
                    if cx + cw <= left.w && ui.button(ui.at(left, cx, cw, left.y + 2.0, 26.0), &l, if self.color_mode == cm { ButtonKind::Primary } else { ButtonKind::Ghost }) {
                        self.color_mode = cm;
                    }
                    cx += cw + 4.0;
                }
                if self.structure.is_none() && cx + 80.0 < left.w {
                    ui.badge(ui.at(left, cx + 6.0, 70.0, left.y + 5.0, 20.0).x, left.y + 5.0, &tr("Example"), t.warning);
                }
                let contacts = s.contacts(8.0, 4);
                let area = Rect::new(left.x, left.y + 36.0, left.w, left.h - 58.0);
                // Representation toggles (3-D) and the 2-D fallback switch, in a row under the title.
                let opts = [mark("Ribbon"), mark("Sticks"), mark("Surface"), mark("Contacts"), mark("Attention"), mark("Mutations")];
                let opt_limit = if self.advanced { opts.len() } else { 3 };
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
                    for (k, o) in opts.iter().take(opt_limit).enumerate() {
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
                    if self.advanced {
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
                    }
                    let stage_area = Rect::new(left.x, oy + 32.0, left.w, left.bottom() - 22.0 - oy - 32.0);
                    let key = format!("{}|{}|{}|{:?}|{}|{}", self.path, self.mol.key(), self.color_mode.key(), self.pick, self.esm_attn.len(), self.esm.is_some());
                    if self.stage.needs_key(&key) {
                        if let Some(sc) = self.page_scene() {
                            self.stage.set(key, sc, ui.input.time);
                        }
                    }
                    let nav_rects = self.stage.draw_controls_rects(stage_area);
                    ctl.extend(nav_rects.iter().copied());
                    let (mx, my) = ui.input.mouse;
                    let on_ctl = ctl.iter().any(|c| c.contains(mx, my));
                    if ui.input.pressed && ui.hover(stage_area) && !on_ctl {
                        self.stage_down = Some((mx, my));
                    }
                    // It turns slowly by itself until it is touched: a molecule is a thing in space.
                    if self.turning == 0 && ui.input.time > 0.0 && self.stage.s3.scene.is_some() {
                        let _ = self.stage.op(&obj! { "op" => "spin", "rate" => 0.22 });
                        self.turning = 1;
                    } else if self.turning == 1 && ui.input.pressed && ui.hover(left) {
                        let _ = self.stage.op(&obj! { "op" => "spin", "rate" => 0.0 });
                        self.turning = 2;
                    }
                    self.stage.draw(ui, ctx, stage_area, &ctl, false);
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
                        let plddt_str = if self.plddt_report.is_some() {
                            s.ca_plddt().get(i).map(|p| format!(" · pLDDT {p:.1}")).unwrap_or_default()
                        } else {
                            String::new()
                        };
                        format!("{}{plddt_str}", trf("Picked {} {} (chain {}) · {} contacts", &[&a.2, &a.1, &a.0, &nb]))
                    }
                    None => trf("{} · {} residues · click one to read it", &[&s.title, &s.ca().len()]),
                };
                ui.label(Rect::new(left.x, left.bottom() - 20.0, left.w, 18.0), &info, 12.0, Font::Regular, t.ink2);

                // Right panel: AlphaFold pLDDT / PAE / InterPro / Comparison summary + Contact map or PAE matrix.
                let mut ry = right.y;
                if let Some(rep) = &self.plddt_report {
                    let af_head = match &self.af_entry {
                        Some(e) => trf("AlphaFold {} ({}) · mean pLDDT {} · {} IDR", &[&e.uniprot_accession, &e.gene, &format!("{:.1}", rep.mean), &rep.idr_regions.len()]),
                        None => trf("pLDDT mean {} · ≥90 {}% · <50 {}%", &[&format!("{:.1}", rep.mean), &format!("{:.0}", rep.frac_very_high * 100.0), &format!("{:.0}", rep.frac_very_low * 100.0)]),
                    };
                    ui.label(ui.at(right, 0.0, right.w, ry, 16.0), &af_head, 11.5, Font::Bold, t.ink);
                    ry += 18.0;
                    draw_plddt_bar(ui, Rect::new(right.x, ry, right.w, 10.0), rep);
                    ry += 14.0;
                    if let Some(e) = &self.af_entry {
                        for w in e.warnings.iter().take(2) {
                            ui.label(ui.at(right, 0.0, right.w, ry, 15.0), &format!("⚠ {w}"), 10.5, Font::Regular, t.warning);
                            ry += 16.0;
                        }
                    }
                    if self.advanced {
                        let mut badges = Vec::new();
                        if let Some(pr) = &self.pae_report {
                            badges.push(trf("PAE domains: {} (mean {} Å)", &[&pr.domains.len(), &format!("{:.1}", pr.mean_pae)]));
                        }
                        if !self.interpro.is_empty() {
                            let names: Vec<String> = self.interpro.iter().take(2).map(|d| format!("{} {}-{}", d.name, d.start, d.end)).collect();
                            badges.push(format!("InterPro: {}", names.join(" · ")));
                        }
                        if !badges.is_empty() {
                            ui.label(ui.at(right, 0.0, right.w, ry, 15.0), &badges.join(" · "), 10.5, Font::Regular, t.ink2);
                            ry += 17.0;
                        }
                    }
                }
                if self.advanced {
                    if let Some((pdb_id, cmp)) = &self.struct_compare {
                        let line = trf("vs PDB {}: TM-score {} · GDT-TS {} · RMSD {} Å · lDDT {}", &[pdb_id, &format!("{:.3}", cmp.tm_score), &format!("{:.3}", cmp.gdt_ts), &format!("{:.2}", cmp.rmsd), &format!("{:.3}", cmp.lddt)]);
                        ui.label(ui.at(right, 0.0, right.w, ry, 16.0), &line, 11.0, Font::Mono, t.series);
                        ry += 18.0;
                    }
                }
                // Matrix switcher: Contact map vs PAE matrix (PAE toggle revealed in Advanced).
                let cm_l = tr("Contact map");
                let cm_w = ui.button_width(&cm_l);
                let show_pae_now = self.advanced && self.show_pae && self.pae.is_some();
                let cm_r = ui.at(right, 0.0, cm_w, ry, 24.0);
                if ui.button(cm_r, &cm_l, if !show_pae_now { ButtonKind::Primary } else { ButtonKind::Ghost }) {
                    self.show_pae = false;
                }
                // What the map shows is said on hover, not in a paragraph over it.
                ui.tooltip(cm_r, tr("Every residue against every other: a bright cell is a pair closer than 8 Å. A line beside the diagonal is a helix."));
                if self.advanced && self.pae.is_some() {
                    let pae_l = tr("PAE matrix");
                    let pae_w = ui.button_width(&pae_l);
                    let pae_r = ui.at(right, cm_w + 6.0, pae_w, ry, 24.0);
                    if ui.button(pae_r, &pae_l, if show_pae_now { ButtonKind::Primary } else { ButtonKind::Ghost }) {
                        self.show_pae = true;
                    }
                    ui.tooltip(pae_r, tr("How sure the prediction is about the distance between every two residues."));
                }
                ry += 32.0;
                let side = right.w.min((right.bottom() - ry).max(80.0));
                if show_pae_now {
                    if let Some(pae) = &self.pae {
                        draw_pae_matrix(ui, ui.at(right, 0.0, side, ry, side), pae, self.pick);
                    }
                } else {
                    let l = s.ca().len();
                    let has_esm = self.esm.as_ref().is_some_and(|(c, _)| c.len() == l);
                    let need_rebuild = match &self.contact_cache {
                        Some((p, cached_l, cached_esm, _)) => p != &self.path || *cached_l != l || *cached_esm != has_esm,
                        None => true,
                    };
                    if need_rebuild {
                        let mut flat = vec![0.0f32; l * l];
                        for &(i, j, d) in &contacts {
                            if i < l && j < l {
                                let v = ((8.0 - d as f32) / 8.0).max(0.0);
                                flat[i * l + j] = v;
                                flat[j * l + i] = v;
                            }
                        }
                        if let Some((c, _)) = &self.esm {
                            if c.len() == l {
                                for i in 0..l {
                                    for j in 0..i {
                                        flat[i * l + j] = c[i][j];
                                    }
                                }
                            }
                        }
                        self.contact_cache = Some((self.path.clone(), l, has_esm, flat));
                    }
                    if let Some((_, n, _, flat)) = &self.contact_cache {
                        draw_matrix_flat(ui, ui.at(right, 0.0, side, ry, side), *n, flat, self.pick);
                    }
                }
            }
            3 => {
                if self.tree.is_none() {
                    let (n, d) = (["a", "b", "c", "d", "e"].map(String::from).to_vec(), vec![vec![0.0, 5.0, 9.0, 9.0, 8.0], vec![5.0, 0.0, 10.0, 10.0, 9.0], vec![9.0, 10.0, 0.0, 8.0, 7.0], vec![9.0, 10.0, 8.0, 0.0, 3.0], vec![8.0, 9.0, 7.0, 3.0, 0.0]]);
                    self.tree = Some(balgo::nj(&n, &d, &mut algo::Tracer::quiet()));
                    self.tree_demo = true;
                }
                if let Some(tr_) = &self.tree {
                    let ol = tr("Open Newick…");
                    let ow = ui.button_width(&ol);
                    if ui.button(ui.at(body, 0.0, ow, body.y, 30.0), &ol, ButtonKind::Primary) {
                        self.choosing = true;
                        modeldive_ui::request_open(false);
                    }
                    // The tree is the page: it grows from its root when it is new, and again on Play.
                    let newick = tr_.to_newick();
                    let now = ui.input.time;
                    if newick != self.tree_seen {
                        self.tree_seen = newick.clone();
                        self.tree_step = if self.tree_player.play(now) { 0 } else { usize::MAX };
                    }
                    let (bar_h, steps) = (40.0, 40usize);
                    let area = Rect::new(body.x, body.y + 38.0, body.w, (body.h - 38.0 - bar_h - 4.0).max(96.0));
                    sc::ground(ui, area);
                    let tint = bio_tab_color(3, t.dark);
                    let mut step = self.tree_step.min(steps - 1);
                    let grow = (step as f32 + self.tree_player.within(now, TREE_SECS)) / steps as f32;
                    show::tree(ui, area.pad(20.0, 46.0, 20.0, 16.0), tr_, grow, &[], tint);
                    let mut chips = Vec::new();
                    if self.tree_demo {
                        chips.push((tr("Example"), Some(t.warning), String::new()));
                    }
                    chips.push((super::f3d::short(&newick, 44), None, format!("{}\n{newick}", tr("Phylogenetic Tree (Neighbor-Joining / Newick)"))));
                    sc::chips(ui, area, 10.0, &chips);
                    let tip = |i: usize| format!("{}%", crate::lang::digits(&((i + 1) * 100 / steps).to_string()));
                    self.tree_player.bar(ui, Rect::new(body.x, area.bottom() + 4.0, body.w, bar_h), id("bio-tree-bar"), &mut step, steps, TREE_SECS, tint, &tip);
                    self.tree_step = step;
                }
            }
            4 => self.draw_algorithms(ui, ctx, body),
            6 => self.genome.draw(ui, body),
            _ => {
                let go = tr("Run");
                let choose = tr("Choose…");
                let go_w = ui.button_width(&go).max(96.0);
                let ch_w = ui.button_width(&choose).max(84.0);
                let w = (body.w - go_w - ch_w - 28.0).max(160.0);
                let path_w = (w * 0.45).max(80.0);
                let seq_w = (w - path_w - 10.0).max(80.0);
                let enter1 = ui.text_field(id("bio-esm-path"), ui.at(body, 0.0, path_w, body.y, 32.0), &mut self.esm_path, &tr("ESM model folder"));
                if ui.button(ui.at(body, path_w + 6.0, ch_w, body.y, 32.0), &choose, ButtonKind::Normal) {
                    self.choosing = true;
                    modeldive_ui::request_open_dir();
                }
                let enter2 = ui.text_field(id("bio-esm-seq"), ui.at(body, path_w + ch_w + 16.0, seq_w, body.y, 32.0), &mut self.esm_seq, &tr("Protein sequence"));
                let running_esm = self.esm_job.is_some();
                if ui.button_enabled(ui.at(body, body.w - go_w, go_w, body.y, 32.0), &go, ButtonKind::Primary, !running_esm && !self.esm_path.trim().is_empty()) || (!running_esm && !self.esm_path.trim().is_empty() && (enter1 || enter2)) {
                    self.start_esm();
                }
                if let Some(job) = self.esm_job.as_ref() {
                    let (p, msg) = job.progress.get();
                    let label = if msg.is_empty() { tr("Running protein model…") } else { msg };
                    super::working(ui, Rect::new(body.x, body.y + 44.0, body.w, (body.h - 44.0).max(120.0)), &label, p);
                } else if let Some((c, scan)) = &self.esm {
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
                    let bp_r = Rect::new(body.x, body.y + 46.0, body.w, (body.h - 46.0).max(200.0));
                    if draw_esm_blueprint(ui, bp_r, bio_tab_color(5, t.dark)) {
                        self.choosing = true;
                        modeldive_ui::request_open_dir();
                    }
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
        if self.tab == 7 {
            s.push_str(&self.life.context());
            s.push(' ');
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
            "view" => obj! { "yaw" => self.angle as f64, "tilt" => self.pitch as f64, "zoom" => self.zoom as f64, "pick" => self.pick.map(Json::from).unwrap_or(Json::Null), "color" => self.color_mode.key(), "matrix" => if self.show_pae { "pae" } else { "contacts" } },
            "alphafold" => self.af_entry.as_ref().map(|e| e.to_json()).unwrap_or(Json::Null),
            "plddt" => self.plddt_report.as_ref().map(|p| p.to_json()).unwrap_or(Json::Null),
            "pae" => self.pae_report.as_ref().map(|p| p.to_json()).unwrap_or(Json::Null),
            "interpro" => Json::Array(self.interpro.iter().map(|d| d.to_json()).collect()),
            "comparison" => self.struct_compare.as_ref().map(|(id, c)| obj! { "pdb_id" => id.as_str(), "metrics" => c.to_json() }).unwrap_or(Json::Null),
            "uniprot_hits" => Json::Array(self.uniprot_hits.iter().map(|h| h.to_json()).collect()),
            "brush" => self.brush.map(|(a, b)| Json::Array(vec![(a + 1).into(), (b + 1).into()])).unwrap_or(Json::Null),
            "genome" => self.genome.data(),
            "replay_step" => self.replay.map(|r| Json::from(r + 1)).unwrap_or(Json::Null),
            "life" => self.life.data(),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use crate::catalog::spec::t;
        use ActionSpec as A;
        let data = t("object", "tab, path, summary, alignment, tree, algorithm (with steps), protein_model, alphafold, plddt, pae, interpro, comparison, view (yaw, tilt, zoom, pick, color, matrix), brush, replay_step, life (process, step, note, results).");
        vec![
            super::eqflow::pane::action(),
            A::new("open", mark("Open a bioinformatics file"), "Open FASTA/FASTQ (also .gz), SAM, BAM, CRAM (v3.0/v3.1), VCF, BCF, GFF3/GTF, BED, PDB, mmCIF, Newick, AnnData (.h5ad: single-cell pipeline) or mzML (spectra) and summarise it (QC for reads); sequence, read, variant and feature files also become genome browser tracks.").path("path", "The file.").req().returns("data", data.clone()),
            A::new("alphafold", mark("Fetch from DeepMind AlphaFold DB"), "Download (or load from local cache) a predicted 3-D structure, pLDDT confidence bands, PAE matrix with rigid domain segmentation, and InterPro domains from DeepMind's AlphaFold Protein Structure Database by UniProt accession.").str("uniprot", "UniProt accession (e.g. P04637).").req().str("compare_pdb", "Optional 4-character RCSB PDB ID to benchmark against (TM-score, GDT-TS, RMSD, lDDT).").long().returns("data", data.clone()),
            A::new("uniprot", mark("Search UniProtKB"), "Search UniProtKB by gene symbol, protein name, organism or accession.").str("query", "Search query (e.g. TP53 human).").req().int("limit", "Maximum hits (1–25).").range(1.0, 25.0).returns("data", data.clone()),
            A::new("pdb", mark("Fetch or compare RCSB PDB structure"), "Download (or load from cache) an experimental mmCIF structure from RCSB PDB; set compare=true to compute TM-score, GDT-TS, RMSD and lDDT against the currently displayed structure.").str("pdb_id", "4-character PDB ID (e.g. 1TUP).").req().bool("compare", "Compare against the active structure instead of replacing it.").long().returns("data", data.clone()),
            A::new("tab", mark("Show a Bioinformatics tab"), "Switch tab: files, alignment, structure, tree, algorithms, protein or genome.").choice("tab", "The tab.", &TAB_KEYS).req(),
            A::new("align", mark("Align two sequences"), "Global Needleman–Wunsch alignment (match 1, mismatch −1, gap −1) of two sequences, shown with its DP table.").str("a", "First sequence.").req().str("b", "Second sequence.").req().returns("data", data.clone()),
            A::new("algorithm", mark("Run a bio algorithm"), "Run one of the bioinformatics algorithms on its built-in example (or text/pattern) with a step trace.").choice("id", "Algorithm id.", &ALGO_IDS).req().str("text", "Main input sequence.").str("pattern", "Second sequence or pattern.").returns("data", data.clone()),
            A::new("protein", mark("Run a protein language model"), "Run an ESM-2 style model folder on a protein sequence: contact map from attention and a masked-marginal mutation scan.").path("path", "The model folder.").req().str("sequence", "Protein sequence (one-letter).").req().long().returns("data", data.clone()),
            A::new("structure", mark("Turn, zoom or pick in the structure"), "Set the structure viewer's yaw and tilt (radians), zoom, colouring (chain, plddt, domains), right matrix (contacts, pae) and picked residue (index along the chain; −1 clears).").num("yaw", "Rotation about the vertical axis.").num("tilt", "Tilt.").range(-1.5, 1.5).num("zoom", "Zoom factor.").range(0.3, 6.0).int("pick", "Residue index to pick.").str("style", "3-D representations, comma separated: ribbon, sticks, surface, contacts, attention, mutations.").choice("color", "Colouring scheme.", &super::bio_mol3d::ColorMode::KEYS).choice("matrix", "Right-hand matrix panel.", &["contacts", "pae"]).bool("flat", "Use the flat 2-D projection instead of the 3-D stage.").returns("data", data.clone()),
            A::new("datasets3d", mark("Open the cells in Datasets 3-D"), "Hand the opened h5ad's cells (PC scores, label, cluster) to Datasets 3-D as a CSV and switch there.").returns("data", data.clone()),
            super::f3d::scene_spec("The structure viewer's 3-D stage (residues ca0…, ribbon, atoms, surface spheres, contacts, attention and mutation overlays): find a residue by its label (K12), focus, labels, walk inside."),
            A::new("brush", mark("Brush alignment columns"), "Select a column range of the pairwise alignment (1-based, inclusive); its DP cells light up. Omit both to clear.").int("from", "First column.").int("to", "Last column.").returns("data", data.clone()),
            A::new("run", mark("Run the protein model"), "Run the ESM-2 style model that is set (or open in the app) on the shown structure's own sequence: its contacts, the attention each residue gets and the mutation scan appear on the structure.").returns("data", data.clone()),
            A::new("show", mark("Show a well-known protein"), "Show the built-in example or a well-known human or jellyfish protein as AlphaFold predicts it (fetched from the AlphaFold database once, then kept on this computer).").choice("name", "The protein.", &SHOWCASE_KEYS).req().returns("data", data.clone()),
            A::new("step", mark("Go to a residue or a step"), "Step along what is shown: the residues of the structure (its contacts light up), or the traced steps of the algorithm on the Algorithms tab. Counts from 0.").int("to", "Residue or step, from 0.").req().range(0.0, 1.0e6).returns("data", data.clone()),
            A::new("replay", mark("Replay a step of the last algorithm run"), "Show traced step n (1-based) of the last bio algorithm run.").int("step", "Step number.").req().returns("data", data.clone()),
            A::new("genome", mark("Go to a place in the genome browser"), "Show a gene (by name) or a locus chrom:start-end (1-based) in the genome browser; optional zoom factor (<1 zooms in).").str("locus", "Gene name or chrom:start-end.").num("zoom", "Zoom factor about the centre.").range(0.01, 100.0).returns("data", data.clone()),
            super::bio_life::action(data.clone()),
            A::new("read", mark("Read the Bioinformatics state"), "The open file's summary, alignment, tree, last algorithm run, AlphaFold DB metadata and protein model output size.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if action == "equations" {
            return Some(ctx.eq.act(&mut ctx.settings, args));
        }
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let r: Result<String, String> = match action {
            "open" => {
                let p = s("path")?;
                self.start_open(&p);
                Ok(trf("Opening {}", &[&p]))
            }
            "alphafold" => {
                let acc = s("uniprot")?;
                self.db_query = acc.clone();
                self.tab = 2;
                self.start_alphafold_with_compare(&acc, s("compare_pdb"));
                match &self.error {
                    Some(e) => Err(e.clone()),
                    None => Ok(trf("Fetching AlphaFold DB structure {}", &[&acc])),
                }
            }
            "uniprot" => {
                let q = s("query")?;
                self.db_query = q.clone();
                let lim = args.get("limit").and_then(Json::as_i64).unwrap_or(6).clamp(1, 25) as usize;
                self.tab = 2;
                self.start_uniprot_limit(&q, lim);
                match &self.error {
                    Some(e) => Err(e.clone()),
                    None => Ok(trf("Searching UniProtKB for {}", &[&q])),
                }
            }
            "pdb" => {
                let pdb_id = s("pdb_id")?;
                self.db_query = pdb_id.clone();
                let compare = args.get("compare").and_then(Json::as_bool).unwrap_or(false);
                self.tab = 2;
                self.start_pdb(&pdb_id, compare);
                match &self.error {
                    Some(e) => Err(e.clone()),
                    None => Ok(trf("Fetching RCSB PDB structure {}", &[&pdb_id])),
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
                if let Some(v) = s("color") {
                    match super::bio_mol3d::ColorMode::parse(&v) {
                        Ok(c) => self.color_mode = c,
                        Err(e) => return Some(format!("⚠ {e}")),
                    }
                }
                if let Some(v) = s("matrix") {
                    self.show_pae = v.eq_ignore_ascii_case("pae") && self.pae.is_some();
                }
                if let Some(v) = args.get("flat").and_then(Json::as_bool) {
                    self.flat = v;
                }
                if let Some(v) = n("pick") {
                    let l = self.structure_or_demo().ca().len();
                    self.pick = if v < 0.0 || v as usize >= l { None } else { Some(v as usize) };
                }
                self.tab = 2;
                Ok(self.data(ctx).to_compact())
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
                Ok(self.data(ctx).to_compact())
            }
            "show" => {
                let want = s("name")?;
                let (key, accession) = SHOWCASE.into_iter().find(|x| x.0 == want)?;
                // What was worked out for the last protein does not belong to this one.
                (self.pick, self.esm, self.error) = (None, None, None);
                self.esm_attn.clear();
                self.tab = 2;
                if accession.is_empty() {
                    self.structure = None;
                } else {
                    self.db_query = accession.to_string();
                    self.start_alphafold(accession);
                }
                match &self.error {
                    Some(e) => Err(e.clone()),
                    None => Ok(key.to_string()),
                }
            }
            "run" => {
                if self.esm_path.trim().is_empty() {
                    // The open model itself, when it is a protein model.
                    if let Some(m) = ctx.model.as_ref().filter(|m| m.source.config().get("model_type").and_then(Json::as_str) == Some("esm")) {
                        self.esm_path = m.source.path().display().to_string();
                    }
                }
                if self.esm_path.trim().is_empty() {
                    Err(tr("No protein model"))
                } else if self.esm_job.is_some() {
                    Ok(tr("Running protein model…"))
                } else {
                    self.esm_seq = self.structure_or_demo().sequence();
                    self.mol.contacts = true;
                    self.mol.attention = true;
                    self.tab = 2;
                    self.start_esm();
                    Ok(tr("Running protein model…"))
                }
            }
            "step" => {
                let k = args.get("to").and_then(Json::as_i64).filter(|k| *k >= 0)? as usize;
                if self.tab == 7 {
                    self.life.go(k);
                } else if self.tab == 4 && self.algo_out.is_some() {
                    let n = self.algo_out.as_ref().map_or(0, |r| r.steps.len());
                    self.replay = Some(k.min(n.saturating_sub(1)));
                    self.algo_player.stop();
                } else {
                    let n = self.structure_or_demo().ca().len();
                    self.pick = Some(k.min(n.saturating_sub(1)));
                    self.mol.contacts = true;
                }
                Ok(self.data(ctx).to_compact())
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
                self.algo_player.stop();
                self.tab = 4;
                Ok(self.data(ctx).to_compact())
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
                Ok(self.data(ctx).to_compact())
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
                    ctx.go = Some(t);
                    Ok(obj! { "csv" => p.as_str(), "view" => "Datasets 3-D" }.to_compact())
                }
                Err(e) => Err(e),
            },
            "life" => {
                self.tab = 7;
                self.life.act(args)
            }
            "read" => Ok(self.data(ctx).to_compact()),
            _ => return None,
        };
        Some(r.unwrap_or_else(|e| format!("⚠ {e}")))
    }

    /// The structure as a walk-inside room: C-alpha spheres (1 nm ≈ 0.1 m scaled up ×4), the
    /// backbone as edges, contacts (or the model's predicted contacts) as thin amber edges, and
    /// an alignment landscape (the DP table as a height field of small spheres) beside it.
    fn scene(&self, _ctx: &Ctx) -> Option<Scene> {
        // The Life tab has a scene of its own: the process of life being worked out.
        if self.tab == 7 {
            return self.life.scene();
        }
        // On the Algorithms tab the run itself, step by step; elsewhere the molecule.
        if self.tab == 4 {
            if let (Some(run), Some(e)) = (&self.algo_out, balgo::entries().get(self.algo_pick)) {
                let n = run.steps.len();
                let at = self.replay.unwrap_or(n.saturating_sub(1)).min(n.saturating_sub(1));
                if let Some(s) = run.steps.get(at) {
                    let mut sc = super::algo_draw::scene(&e.name, e.kind, &s.frame, &self.algo_input, &modeldive_ui::Theme::for_frame(true));
                    sc.source = "Bioinformatics".into();
                    sc.timeline = Some((n, at + 1));
                    sc.title = format!("{} — {}", e.name, s.note);
                    return Some(sc);
                }
            }
        }
        self.build_scene()
    }
}

impl Bio {
    /// The structure on its own (Structure tab's stage): representations from `self.mol`.
    pub fn structure_scene(&self) -> Option<Scene> {
        self.structure_scene_as(self.mol)
    }

    /// The scene without its floating title: on the page the title stands above it.
    fn page_scene(&self) -> Option<Scene> {
        let mut sc = self.structure_scene()?;
        sc.nodes.retain(|n| n.id != "title");
        Some(sc)
    }

    fn structure_scene_as(&self, mol: super::bio_mol3d::MolStyle) -> Option<Scene> {
        let s = self.structure_or_demo();
        let l = s.ca().len();
        let contacts: Vec<(usize, usize, f32)> = match &self.esm {
            Some((cm, _)) if cm.len() == l => (0..l).flat_map(|i| (i + 4..l).map(move |j| (i, j))).filter(|&(i, j)| cm[i][j] > 0.5).map(|(i, j)| (i, j, cm[i][j])).collect(),
            _ => s.contacts(8.0, 4).into_iter().map(|(i, j, d)| (i, j, ((8.0 - d) / 8.0) as f32)).collect(),
        };
        let scan: &[Vec<f32>] = self.esm.as_ref().map(|e| e.1.as_slice()).unwrap_or(&[]);
        let plddt = s.ca_plddt();
        let domains: &[Option<usize>] = self.pae_report.as_ref().map(|r| r.residue_domain.as_slice()).unwrap_or(&[]);
        let ov = super::bio_mol3d::Overlays { contacts: &contacts, attention: &self.esm_attn, scan, pick: self.pick, color_mode: self.color_mode, plddt: &plddt, domains };
        let mut sc = super::bio_mol3d::structure_scene(&s, mol, &ov, &self.path);
        sc.title = tr("Bioinformatics");
        // The headset walks along the chain by its timeline, one residue at a time.
        sc.timeline = (l > 1).then(|| (l, self.pick.map_or(1, |p| p + 1)));
        Some(sc)
    }

    /// The headset / world scene: the structure plus the alignment landscape, mutation-scan
    /// landscape and h5ad cells beside it.
    pub fn build_scene(&self) -> Option<Scene> {
        // Side chains are shown too, unless the structure is too large to draw them all.
        let mut mol = self.mol;
        mol.sticks |= self.structure_or_demo().atoms.len() <= 2500;
        let mut sc = self.structure_scene_as(mol)?;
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
        // (Only of this very chain: what was worked out for another one is not shown under it.)
        if let Some((_, scan)) = self.esm.as_ref().filter(|e| e.1.len() == self.structure_or_demo().ca().len()) {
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

/// The page's one accent: every tab uses it, so colour is left to say something in the results.
fn bio_tab_color(_tab: usize, dark: bool) -> Color {
    if dark {
        Color::hex(0x4e8eff)
    } else {
        Color::hex(0x2563eb)
    }
}

/// Bespoke pure-vector icon for each Bioinformatics workspace tab.
fn draw_bio_tab_icon(c: &mut Canvas, r: Rect, idx: usize, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 16.0).max(0.75);
    match idx {
        0 => {
            // Files / DNA double helix.
            let mut s1 = [(0.0f32, 0.0f32); 7];
            let mut s2 = [(0.0f32, 0.0f32); 7];
            for i in 0..7 {
                let u = i as f32 / 6.0;
                let x = cx - 5.2 * k + u * 10.4 * k;
                let amp = (u * std::f32::consts::TAU).sin() * 3.8 * k;
                s1[i] = (x, cy - amp);
                s2[i] = (x, cy + amp);
                if i == 1 || i == 3 || i == 5 {
                    c.line(x, cy - amp, x, cy + amp, 1.0, col.with_alpha(0.50));
                }
            }
            c.polyline(&s1, 1.35, col);
            c.polyline(&s2, 1.35, col.with_alpha(0.75));
        }
        1 => {
            // Alignment: paired base blocks.
            for (i, w) in [4.2f32, 3.0, 2.2].iter().enumerate() {
                let x = cx - 5.2 * k + i as f32 * 3.8 * k;
                c.fill_round_rect(Rect::new(x, cy - 4.4 * k, *w * k, 3.0 * k), 0.9, col);
                c.fill_round_rect(Rect::new(x, cy + 1.4 * k, *w * k, 3.0 * k), 0.9, col.with_alpha(0.65));
                c.line(x + *w * 0.5 * k, cy - 1.2 * k, x + *w * 0.5 * k, cy + 1.2 * k, 1.0, col.with_alpha(0.55));
            }
        }
        2 => {
            // Structure: 3-D protein fold ribbon / hexagon atom ring.
            c.polyline(&[(cx, cy - 5.2 * k), (cx + 4.6 * k, cy - 2.4 * k), (cx + 4.6 * k, cy + 2.6 * k), (cx, cy + 5.2 * k), (cx - 4.6 * k, cy + 2.6 * k), (cx - 4.6 * k, cy - 2.4 * k), (cx, cy - 5.2 * k)], 1.25, col);
            c.fill_circle(cx, cy - 5.2 * k, 1.5 * k, col);
            c.fill_circle(cx + 4.6 * k, cy + 2.6 * k, 1.5 * k, col);
            c.fill_circle(cx - 4.6 * k, cy + 2.6 * k, 1.5 * k, col);
        }
        3 => {
            // Tree: phylogenetic clade branches.
            c.line(cx - 5.2 * k, cy, cx - 1.4 * k, cy, 1.3, col);
            c.polyline(&[(cx + 3.6 * k, cy - 4.0 * k), (cx - 1.4 * k, cy - 4.0 * k), (cx - 1.4 * k, cy + 4.0 * k), (cx + 3.6 * k, cy + 4.0 * k)], 1.25, col);
            c.fill_circle(cx + 4.0 * k, cy - 4.0 * k, 1.6 * k, col);
            c.fill_circle(cx + 4.0 * k, cy + 4.0 * k, 1.6 * k, col);
        }
        4 => {
            // Algorithms: traced matrix / DP path.
            c.stroke_round_rect(Rect::new(cx - 4.8 * k, cy - 4.8 * k, 9.6 * k, 9.6 * k), 1.6, 1.15, col.with_alpha(0.65));
            c.polyline(&[(cx - 3.2 * k, cy - 3.0 * k), (cx - 0.4 * k, cy - 0.2 * k), (cx + 1.0 * k, cy + 2.8 * k), (cx + 3.2 * k, cy + 3.0 * k)], 1.5, col);
        }
        5 => {
            // Protein model: neural contact grid + sparkle.
            for dx in [-3.2f32, 0.0, 3.2] {
                for dy in [-3.2f32, 0.0, 3.2] {
                    let diag = (dx - dy).abs() < 0.1;
                    c.fill_circle(cx + dx * k, cy + dy * k, if diag { 1.4 * k } else { 0.9 * k }, col.with_alpha(if diag { 1.0 } else { 0.45 }));
                }
            }
        }
        6 => {
            // Genome browser: stacked coordinate tracks.
            c.fill_round_rect(Rect::new(cx - 5.2 * k, cy - 4.2 * k, 6.2 * k, 2.2 * k), 0.8, col);
            c.fill_round_rect(Rect::new(cx - 1.2 * k, cy - 1.0 * k, 6.4 * k, 2.2 * k), 0.8, col.with_alpha(0.75));
            c.fill_round_rect(Rect::new(cx - 4.2 * k, cy + 2.2 * k, 8.2 * k, 2.2 * k), 0.8, col.with_alpha(0.55));
        }
        _ => {
            // Life: a helix turning into a chain of amino acids.
            let mut s1 = [(0.0f32, 0.0f32); 7];
            for i in 0..7 {
                let u = i as f32 / 6.0;
                let x = cx - 5.4 * k + u * 6.0 * k;
                s1[i] = (x, cy + (u * std::f32::consts::TAU).sin() * 3.4 * k);
            }
            c.polyline(&s1, 1.3, col);
            for (i, dy) in [-2.4f32, 0.6, 3.0].iter().enumerate() {
                c.fill_circle(cx + (1.6 + i as f32 * 1.8) * k, cy + dy * k, 1.3 * k, col.with_alpha(0.85 - i as f32 * 0.18));
            }
        }
    }
}

/// Icon-equipped horizontal mode switcher bar for Bioinformatics (single-line, RTL-safe).
fn draw_bio_mode_bar(ui: &mut Ui, r: Rect, active: usize) -> Option<usize> {
    let t = ui.theme.clone();
    let subs = [
        tr("Open local bio files & browse AlphaFold DB, RCSB PDB, and UniProtKB"),
        tr("Align DNA, RNA, or protein sequences with interactive DP tracing"),
        tr("Interactive 3-D molecular viewer, AlphaFold pLDDT, PAE & contacts"),
        tr("Visualise Neighbor-Joining & Newick phylogenetic trees"),
        tr("Run and step through 33 built-in bioinformatics algorithms"),
        tr("Predict residue contacts & mutational effects with ESM-2"),
        tr("Browse genomic reference tracks, aligned reads & variants"),
        tr("DNA, RNA, protein synthesis, mutations and lab work, step by step in 3-D"),
    ];
    let items: Vec<(String, String, Color, f32)> = TABS
        .iter()
        .enumerate()
        .map(|(i, &name)| {
            let lbl = tr(name);
            let col = bio_tab_color(i, t.dark);
            let w = (ui.text_width(&lbl, 12.0, Font::Bold) + 40.0).max(88.0);
            (lbl, subs[i].clone(), col, w)
        })
        .collect();
    let total_w: f32 = items.iter().map(|it| it.3).sum::<f32>() + (items.len().saturating_sub(1)) as f32 * 7.0;
    let mut picked = None;
    crate::components::hstrip(ui, id("bio-mode-tabs"), r, total_w, t.page, |ui, sr, sx| {
        let mut ox = 0.0f32;
        for (i, (lbl, sub, col, w)) in items.iter().enumerate() {
            let cr = ui.at(sr, ox - sx, *w, sr.y + 1.0, 34.0);
            let on = i == active;
            let hov = ui.hover(cr);
            ui.canvas.fill_round_rect(
                cr,
                9.0,
                if on { col.with_alpha(if t.dark { 0.22 } else { 0.12 }) } else if hov { t.surface.mix(*col, if t.dark { 0.10 } else { 0.05 }) } else { t.surface },
            );
            ui.canvas.stroke_round_rect(
                cr,
                9.0,
                if on { 1.35 } else { 1.0 },
                if on { col.with_alpha(0.78) } else if hov { col.with_alpha(0.42) } else { t.border.with_alpha(0.70) },
            );
            let ic = ui.at(cr, 9.0, 16.0, cr.y + 9.0, 16.0);
            draw_bio_tab_icon(ui.canvas, ic, i, if on || hov { *col } else { t.muted });
            ui.label(
                ui.at(cr, 30.0, (cr.w - 36.0).max(24.0), cr.y + 8.0, 18.0),
                lbl,
                12.0,
                if on { Font::Bold } else { Font::Medium },
                if on { *col } else if hov { t.ink } else { t.ink2 },
            );
            if hov {
                ui.set_cursor(Cursor::Hand);
                ui.tooltip(cr, sub.clone());
            }
            if ui.clicked(cr) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, cr, lbl, on) {
                picked = Some(i);
            }
            ox += *w + 7.0;
        }
    });
    picked
}

/// Pure-vector glowing DNA double-helix & molecular node artwork for the Bioinformatics hero banner.
fn draw_bio_hero_art(c: &mut Canvas, r: Rect, teal: Color, indigo: Color, dark: bool) {
    let mid_y = r.y + r.h * 0.5;
    let amp = (r.h * 0.34).min(30.0);
    let pad = 12.0;
    let w = (r.w - 2.0 * pad).max(60.0);

    // Subtle soft ambient orbital glow behind the helix.
    c.fill_circle(r.x + r.w * 0.52, mid_y, r.h * 0.48, teal.with_alpha(if dark { 0.12 } else { 0.08 }));
    c.fill_circle(r.x + r.w * 0.68, mid_y - 6.0, r.h * 0.36, indigo.with_alpha(if dark { 0.12 } else { 0.07 }));

    let steps = 28usize;
    let mut strand_a = Vec::with_capacity(steps + 1);
    let mut strand_b = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let u = i as f32 / steps as f32;
        let x = r.x + pad + u * w;
        let phase = u * std::f32::consts::TAU * 1.65;
        let ya = mid_y + phase.sin() * amp;
        let yb = mid_y - phase.sin() * amp;
        strand_a.push((x, ya));
        strand_b.push((x, yb));
        if i % 3 == 1 {
            let rung_col = if (i / 3) % 2 == 0 { teal } else { indigo };
            c.line(x, ya, x, yb, 1.3, rung_col.with_alpha(if dark { 0.55 } else { 0.42 }));
            c.fill_circle(x, ya, 3.0, teal);
            c.fill_circle(x, yb, 3.0, indigo);
        }
    }
    c.polyline(&strand_a, 2.2, teal);
    c.polyline(&strand_b, 2.2, indigo);
}

/// Bespoke vector icon for database hub cards (0 = AlphaFold, 1 = RCSB PDB, 2 = UniProt, 3 = Local Formats).
fn draw_bio_db_icon(c: &mut Canvas, r: Rect, kind: u8, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 18.0).max(0.7);
    match kind {
        0 => {
            // AlphaFold ribbon loop.
            let mut pts = [(0.0f32, 0.0f32); 9];
            for (i, pt) in pts.iter_mut().enumerate() {
                let u = i as f32 / 8.0;
                *pt = (cx - 6.4 * k + u * 12.8 * k, cy - (u * std::f32::consts::TAU * 1.25).sin() * 4.8 * k);
            }
            c.polyline(&pts, 2.0, col);
            c.fill_circle(pts[2].0, pts[2].1, 2.0 * k, col);
            c.fill_circle(pts[6].0, pts[6].1, 2.0 * k, col);
        }
        1 => {
            // RCSB PDB 3-D crystal cube.
            c.polyline(&[(cx, cy - 6.4 * k), (cx + 5.8 * k, cy - 3.0 * k), (cx + 5.8 * k, cy + 3.2 * k), (cx, cy + 6.4 * k), (cx - 5.8 * k, cy + 3.2 * k), (cx - 5.8 * k, cy - 3.0 * k), (cx, cy - 6.4 * k)], 1.5, col);
            c.line(cx, cy - 0.2 * k, cx, cy + 6.2 * k, 1.3, col.with_alpha(0.70));
            c.line(cx, cy - 0.2 * k, cx + 5.6 * k, cy - 3.0 * k, 1.3, col.with_alpha(0.70));
            c.line(cx, cy - 0.2 * k, cx - 5.6 * k, cy - 3.0 * k, 1.3, col.with_alpha(0.70));
        }
        2 => {
            // UniProt knowledgebase search + sequence bars.
            c.stroke_circle(cx - 1.5 * k, cy - 1.4 * k, 4.4 * k, 1.5, col);
            c.line(cx + 1.8 * k, cy + 1.9 * k, cx + 5.6 * k, cy + 5.6 * k, 1.8, col);
            c.fill_circle(cx - 1.5 * k, cy - 1.4 * k, 1.6 * k, col.with_alpha(0.7));
        }
        _ => {
            // Local file formats: stacked folders/layers.
            c.stroke_round_rect(Rect::new(cx - 5.2 * k, cy - 4.6 * k, 10.4 * k, 9.2 * k), 1.8, 1.3, col);
            c.line(cx - 2.8 * k, cy - 1.2 * k, cx + 2.8 * k, cy - 1.2 * k, 1.2, col);
            c.line(cx - 2.8 * k, cy + 1.8 * k, cx + 1.8 * k, cy + 1.8 * k, 1.2, col.with_alpha(0.7));
        }
    }
}

fn bio_base_color(ch: char, dark: bool) -> Color {
    match ch.to_ascii_uppercase() {
        'A' => if dark { Color::hex(0x34d399) } else { Color::hex(0x059669) },
        'T' | 'U' => if dark { Color::hex(0xfb7185) } else { Color::hex(0xe11d48) },
        'G' => if dark { Color::hex(0xfbbf24) } else { Color::hex(0xd97706) },
        'C' => if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) },
        '-' => if dark { Color::hex(0x94a3b8) } else { Color::hex(0x64748b) },
        _ => if dark { Color::hex(0xa78bfa) } else { Color::hex(0x7c3aed) },
    }
}

/// Visual ESM-2 Protein Language Model blueprint card shown before a checkpoint is chosen.
fn draw_esm_blueprint(ui: &mut Ui, r: Rect, accent: Color) -> bool {
    let t = ui.theme.clone();
    let p = ui.panel(r, &tr("ESM-2 Protein Language Model Studio"));
    let mut choose_clicked = false;
    ui.scroll(id("bio-esm-blueprint"), p, |ui, a| {
        let mut y = a.y;
        let aw = (a.w - 6.0).max(200.0);

        // 3-stage pipeline graphic.
        let diag = Rect::new(a.x, y, aw, 124.0);
        ui.canvas.fill_round_rect(diag, 10.0, accent.with_alpha(if t.dark { 0.12 } else { 0.055 }));
        ui.canvas.stroke_round_rect(diag, 10.0, 1.0, accent.with_alpha(0.30));
        let pad = 16.0;
        let bw = ((aw - 2.0 * pad - 60.0) / 3.0).max(80.0);
        let b1 = ui.at(diag, pad, bw, diag.y + 20.0, 62.0);
        let b2 = ui.at(diag, pad + bw + 30.0, bw, diag.y + 20.0, 62.0);
        let b3 = ui.at(diag, pad + 2.0 * (bw + 30.0), bw, diag.y + 20.0, 62.0);
        for (box_r, title, sub, hi) in [
            (b1, tr("Amino Acid Sequence"), "MKTAYIAKQRQ…", false),
            (b2, tr("ESM-2 Transformer"), "Attention heads", true),
            (b3, tr("Contacts & Mutations"), "2-D map + 20-AA Δlog p", true),
        ] {
            ui.canvas.fill_round_rect(box_r, 8.5, if hi { accent.with_alpha(if t.dark { 0.22 } else { 0.11 }) } else { t.surface });
            ui.canvas.stroke_round_rect(box_r, 8.5, if hi { 1.3 } else { 1.0 }, if hi { accent.with_alpha(0.75) } else { t.border });
            ui.label_center(Rect::new(box_r.x + 6.0, box_r.y + 13.0, box_r.w - 12.0, 16.0), &title, 11.5, Font::Bold, if hi { accent } else { t.ink });
            ui.label_center(Rect::new(box_r.x + 6.0, box_r.y + 34.0, box_r.w - 12.0, 15.0), sub, 10.0, Font::Mono, t.muted);
        }
        let my = diag.y + 51.0;
        let flowing = ui.hover(diag) && ui.input.time > 0.0;
        for (left_b, right_b) in [(b1, b2), (b2, b3)] {
            let (x0, x1) = if left_b.x < right_b.x { (left_b.right() + 4.0, right_b.x - 4.0) } else { (left_b.x - 4.0, right_b.right() + 4.0) };
            let dir = if x1 > x0 { 1.0 } else { -1.0 };
            ui.canvas.line(x0, my, x1, my, 1.5, accent);
            ui.canvas.polyline(&[(x1 - 5.0 * dir, my - 3.5), (x1, my), (x1 - 5.0 * dir, my + 3.5)], 1.5, accent);
            // What flows along the arrows shows while the drawing is pointed at.
            if flowing {
                let u = (ui.input.time as f32 * 0.9).fract();
                ui.canvas.fill_circle(x0 + (x1 - x0) * u, my, 3.2, accent.with_alpha(1.0 - u * 0.5));
                ui.state.animating = true;
            }
        }
        ui.label(ui.at(diag, pad, aw - 2.0 * pad, diag.y + 94.0, 18.0), &tr("Point to any local ESM-2 safetensors folder (config.json, model.safetensors, vocab.txt) — runs 100% locally."), 10.5, Font::Regular, t.muted);
        y += diag.h + 16.0;

        let lbl = tr("Choose ESM-2 Checkpoint Folder…");
        let lw = ui.button_width(&lbl).clamp(210.0, 290.0);
        if ui.button(ui.at(Rect::new(a.x, y, aw, 34.0), 0.0, lw, y, 34.0), &lbl, ButtonKind::Primary) {
            choose_clicked = true;
        }
        y + 42.0 - a.y
    });
    choose_clicked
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
        assert_eq!((b.a.as_str(), b.b.as_str()), (EXAMPLE_A, EXAMPLE_B));
        (b.a, b.b) = ("GATTACA".into(), "GCATGCU".into());
        b.align();
        assert_eq!(b.aln.as_ref().unwrap().score, 0.0);
        assert_eq!(b.dp[7][7], 0.0);
        let sc = b.build_scene().unwrap();
        assert!(sc.nodes.len() > 22 && sc.edges.len() > 21);
        assert_eq!(sc.style, "world");
        assert!(sc.nodes.iter().any(|n| n.id == "ca0" && n.label == "M1"));
        // h5ad → Datasets 3-D hand-off writes a CSV with PC scores, label, cluster and targets Datasets 3-D.
        let fix = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../core/tests/bio_data/tables/pbmc_csr.h5ad");
        {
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
