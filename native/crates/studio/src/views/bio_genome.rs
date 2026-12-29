//! Genome / track browser for the Bioinformatics view (ROADMAP 6v round two): a reference
//! (FASTA), read pileup (SAM/BAM/CRAM), coverage, variants (VCF/BCF) and annotations (GFF/GTF/BED)
//! on one coordinate axis, zoomable from the whole chromosome down to single bases; search by
//! gene name or `chrom:start-end`; drag to pan, wheel / pinch to zoom, double-click to zoom in.
//! With nothing opened it shows a synthetic genome (reads with planted SNVs, called variants,
//! three genes) so the browser always has something to show.

use modeldive_analysis::bio2;
use modeldive_core::bio::{self, Feature, Sam, SamRec, Variant};
use modeldive_core::Json;
use modeldive_core::obj;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use crate::lang::{tr, trf};

#[derive(Default)]
pub struct Genome {
    /// Reference sequences (name, bases).
    pub refs: Vec<(String, String)>,
    pub sam: Option<Sam>,
    pub vars: Vec<Variant>,
    pub feats: Vec<Feature>,
    pub chrom: String,
    /// View window, 0-based half-open.
    pub start: f64,
    pub end: f64,
    pub query: String,
    pub note: Option<String>,
    drag: Option<f32>,
    pub demo: bool,
    /// Big files read through their index (rounds three & five): BAM + BAI/CSI, CRAM + CRAI, bgzip text + TBI/CSI.
    pub ibam: Option<modeldive_core::bio_index::IndexedBam>,
    pub icram: Option<modeldive_core::bio_index::IndexedCram>,
    pub itext: Vec<(&'static str, modeldive_core::bio_index::Tabix)>,
    /// The window last fetched (chrom, beg, end) and what that fetch cost.
    window: Option<(String, i64, i64)>,
    pub fetched: (usize, usize),
    /// Raw CRAM bytes retained so opening the matching FASTA afterwards automatically re-decodes.
    cram_raw: Option<Vec<u8>>,
    pub cram_missing_ref: bool,
    /// The reads that were last seen landing (chromosome and how many), and when they began.
    land: (String, f64),
}

/// Widest window whose reads are fetched (wider views show the index's coverage only).
pub const MAX_FETCH: f64 = 2_000_000.0;

impl Genome {
    /// The synthetic demo genome: 2 kb reference, 30× reads with a het SNV at 60 and hom at 120
    /// (from `bio2::synthetic_sam`), the pileup caller's calls, and three genes.
    pub fn demo() -> Genome {
        let r = modeldive_analysis::bio::random_dna(2000, 42);
        let (sam, r) = bio2::synthetic_sam(&r, 30, 60, 7);
        let p = bio2::pileup(&sam, "chr1", r.len(), 20);
        let calls = bio2::call_variants(&r, &p, 8, 0.25, &mut modeldive_analysis::algo::Tracer::quiet());
        let vars = bio::read_vcf(bio2::calls_vcf("chr1", &calls).as_bytes()).map(|v| v.vars).unwrap_or_default();
        let gene = |name: &str, s: u64, e: u64, strand: char| Feature { seqid: "chr1".into(), source: "demo".into(), kind: "gene".into(), start: s, end: e, score: None, strand, attrs: vec![("Name".into(), name.into())] };
        let feats = vec![gene("alpha", 20, 400, '+'), gene("beta", 700, 1150, '-'), gene("gamma", 1400, 1900, '+')];
        Genome { refs: vec![("chr1".into(), r)], sam: Some(sam), vars, feats, chrom: "chr1".into(), start: 0.0, end: 2000.0, demo: true, ..Default::default() }
    }

    /// Add a parsed file's content as a track (replacing the demo on the first real file).
    pub fn add_file(&mut self, kind: &str, raw: &[u8], data: &[u8]) -> Result<(), String> {
        if self.demo {
            *self = Genome::default();
        }
        match kind {
            "fasta" => {
                self.refs = bio::read_fasta(raw)?.into_iter().map(|r| (r.id, r.seq)).collect();
                if let Some(cram_bytes) = self.cram_raw.as_deref() {
                    if let Ok(cr) = bio::read_cram_with_refs(cram_bytes, &self.refs) {
                        self.sam = Some(cr.sam);
                        self.cram_missing_ref = cr.missing_ref_slices > 0;
                        self.note = if self.cram_missing_ref {
                            Some(format!("⚠ {}", tr("Open the matching FASTA reference to reconstruct reference-matched bases in this CRAM")))
                        } else {
                            None
                        };
                    }
                }
                if let Some(ic) = self.icram.as_mut() {
                    ic.set_refs(&self.refs);
                    self.window = None;
                    self.refresh();
                }
            }
            "sam" => {
                self.ibam = None;
                self.icram = None;
                self.cram_raw = None;
                self.cram_missing_ref = false;
                self.sam = Some(bio::read_sam(raw)?);
            }
            "bam" => {
                self.ibam = None;
                self.icram = None;
                self.cram_raw = None;
                self.cram_missing_ref = false;
                self.sam = Some(bio::read_bam(data)?);
            }
            "cram" => {
                self.ibam = None;
                self.icram = None;
                let cr = bio::read_cram_with_refs(data, &self.refs)?;
                self.sam = Some(cr.sam);
                self.cram_raw = Some(data.to_vec());
                self.cram_missing_ref = cr.missing_ref_slices > 0;
                self.note = if self.cram_missing_ref {
                    Some(format!("⚠ {}", tr("Open the matching FASTA reference to reconstruct reference-matched bases in this CRAM")))
                } else if cr.used_embedded_ref {
                    if cr.minor == 1 {
                        Some(tr("CRAM v3.1 decoded with embedded slice reference"))
                    } else {
                        Some(tr("CRAM v3.0 decoded with embedded slice reference"))
                    }
                } else {
                    None
                };
            }
            "vcf" => self.vars = bio::read_vcf(raw)?.vars,
            "bcf" => self.vars = modeldive_core::bio_bin::read_bcf(data)?.vars,
            "gff" => self.feats = bio::read_gff(raw)?,
            "bed" => self.feats = bio::read_bed(raw)?,
            _ => return Ok(()),
        }
        if self.chrom.is_empty() || self.len_of(&self.chrom) == 0 {
            self.chrom = self.chroms().first().cloned().unwrap_or_default();
            self.start = 0.0;
            self.end = self.len_of(&self.chrom).max(1) as f64;
        }
        Ok(())
    }

    /// Open a big file through its index instead of reading it whole: BAM (`.bai`/`.csi`),
    /// CRAM v3.0/v3.1 (`.crai` or streaming header pass), or bgzip VCF / GFF / BED (`.tbi`/`.csi`).
    pub fn open_indexed(&mut self, kind: &str, path: &str) -> Result<String, String> {
        use modeldive_core::bio_index::{IndexedBam, IndexedCram, Tabix, TbiConf};
        if self.demo {
            *self = Genome::default();
        }
        let msg = match kind {
            "bam" => {
                let b = IndexedBam::open(path)?;
                self.sam = Some(Sam { header: b.header.header.clone(), refs: b.header.refs.clone(), recs: vec![] });
                let how = if b.csi.is_some() {
                    if b.from_file { "from .csi" } else { "CSI index built by streaming" }
                } else if b.from_file {
                    "from .bai"
                } else {
                    "index built by streaming"
                };
                let m = format!("BAM opened by index ({how}, {} references)", b.header.refs.len());
                self.icram = None;
                self.cram_raw = None;
                self.cram_missing_ref = false;
                self.ibam = Some(b);
                m
            }
            "cram" => {
                let ic = IndexedCram::open(path, &self.refs)?;
                self.sam = Some(Sam { header: ic.header.header.clone(), refs: ic.header.refs.clone(), recs: vec![] });
                let how = if ic.from_file { "from .crai" } else { "index built by streaming" };
                let m = format!("CRAM v{}.{} opened by index ({how}, {} references, {} slices)", ic.major, ic.minor, ic.header.refs.len(), ic.crai.entries.len());
                self.ibam = None;
                self.cram_raw = None;
                self.icram = Some(ic);
                m
            }
            "vcf" | "gff" | "bed" => {
                let conf = match kind {
                    "vcf" => TbiConf::vcf(),
                    "gff" => TbiConf::gff(),
                    _ => TbiConf::bed(),
                };
                let t = Tabix::open(path, conf)?;
                let how = if t.csi.is_some() {
                    if t.from_file { "from .csi" } else { "CSI index built by streaming" }
                } else if t.from_file {
                    "from .tbi"
                } else {
                    "built by streaming"
                };
                let m = format!("{} opened by index ({how}, {} sequences)", kind.to_uppercase(), t.tbi.names.len());
                let k: &'static str = match kind {
                    "vcf" => "vcf",
                    "gff" => "gff",
                    _ => "bed",
                };
                self.itext.retain(|x| x.0 != k);
                self.itext.push((k, t));
                m
            }
            _ => return Err(format!("no index reader for {kind}")),
        };
        self.window = None;
        if self.chrom.is_empty() || self.len_of(&self.chrom) == 0 {
            self.chrom = self.chroms().first().cloned().unwrap_or_default();
            self.start = 0.0;
            self.end = (self.len_of(&self.chrom).max(1) as f64).min(20_000.0);
        }
        self.refresh();
        Ok(msg)
    }

    /// Fetch the reads / lines of the current window (with a half-window margin each side) when
    /// the view moved outside the last fetched window.
    pub fn refresh(&mut self) {
        if self.ibam.is_none() && self.icram.is_none() && self.itext.is_empty() {
            return;
        }
        let w = self.end - self.start;
        let (b, e) = (self.start as i64, self.end as i64);
        if let Some((c, wb, we)) = &self.window {
            if *c == self.chrom && *wb <= b && *we >= e && ((we - wb) as f64) < 4.0 * w.max(1.0) {
                return;
            }
        }
        let (fb, fe) = ((self.start - w / 2.0).max(0.0) as i64, (self.end + w / 2.0) as i64);
        let mut blocks = 0;
        let mut n = 0;
        if let (Some(ib), Some(sam)) = (self.ibam.as_mut(), self.sam.as_mut()) {
            sam.recs.clear();
            if w <= MAX_FETCH {
                match ib.fetch(&self.chrom, fb, fe, 400_000) {
                    Ok((r, k)) => {
                        n += r.len();
                        blocks += k;
                        sam.recs = r;
                    }
                    Err(e) => self.note = Some(format!("⚠ {e}")),
                }
            } else {
                self.note = Some(tr("Zoom in below 2 Mb to load reads from the index"));
            }
        }
        if let (Some(ic), Some(sam)) = (self.icram.as_mut(), self.sam.as_mut()) {
            sam.recs.clear();
            if w <= MAX_FETCH {
                match ic.fetch(&self.chrom, fb, fe, 400_000) {
                    Ok((r, slices)) => {
                        n += r.len();
                        blocks += slices;
                        sam.recs = r;
                        self.cram_missing_ref = ic.missing_ref_slices > 0;
                        if self.cram_missing_ref {
                            self.note = Some(format!("⚠ {}", tr("Open the matching FASTA reference to reconstruct reference-matched bases in this CRAM")));
                        } else if self.note.as_deref().is_some_and(|s| s.contains("FASTA")) {
                            self.note = None;
                        }
                    }
                    Err(e) => self.note = Some(format!("⚠ {e}")),
                }
            } else {
                self.note = Some(tr("Zoom in below 2 Mb to load reads from the index"));
            }
        }
        let mut vars = Vec::new();
        let mut feats = Vec::new();
        for (k, t) in self.itext.iter_mut() {
            match t.fetch(&self.chrom, fb, fe, 200_000) {
                Ok((lines, used)) => {
                    blocks += used;
                    n += lines.len();
                    let text = t.meta.join("\n") + "\n" + &lines.join("\n");
                    match *k {
                        "vcf" => vars.extend(bio::read_vcf(text.as_bytes()).map(|v| v.vars).unwrap_or_default()),
                        "gff" => feats.extend(bio::read_gff(text.as_bytes()).unwrap_or_default()),
                        _ => feats.extend(bio::read_bed(text.as_bytes()).unwrap_or_default()),
                    }
                }
                Err(e) => self.note = Some(format!("⚠ {e}")),
            }
        }
        if self.itext.iter().any(|x| x.0 == "vcf") {
            self.vars = vars;
        }
        if self.itext.iter().any(|x| x.0 != "vcf") {
            self.feats = feats;
        }
        self.fetched = (n, blocks);
        self.window = Some((self.chrom.clone(), fb, fe));
    }

    pub fn has_data(&self) -> bool {
        self.ibam.is_some() || self.icram.is_some() || !self.itext.is_empty() || !self.refs.is_empty() || self.sam.is_some() || !self.vars.is_empty() || !self.feats.is_empty()
    }

    pub fn chroms(&self) -> Vec<String> {
        let mut v: Vec<String> = self.refs.iter().map(|r| r.0.clone()).collect();
        if let Some(s) = &self.sam {
            v.extend(s.refs.iter().map(|r| r.0.clone()));
        }
        v.extend(self.vars.iter().map(|x| x.chrom.clone()));
        v.extend(self.feats.iter().map(|f| f.seqid.clone()));
        v.extend(self.itext.iter().flat_map(|t| t.1.tbi.names.iter().cloned()));
        let mut seen = std::collections::HashSet::new();
        v.retain(|c| seen.insert(c.clone()));
        v
    }

    /// Length of a chromosome from the best source (reference, BAM/CRAM header, VCF contig meta, then data extent).
    pub fn len_of(&self, c: &str) -> u64 {
        if let Some(r) = self.refs.iter().find(|r| r.0 == c) {
            return r.1.len() as u64;
        }
        if let Some(l) = self.sam.as_ref().and_then(|s| s.refs.iter().find(|r| r.0 == c)).map(|r| r.1) {
            return l;
        }
        let v = self.vars.iter().filter(|x| x.chrom == c).map(|x| x.pos + 10).max().unwrap_or(0);
        let f = self.feats.iter().filter(|x| x.seqid == c).map(|x| x.end + 10).max().unwrap_or(0);
        // Tabix / CSI-only sequences: check VCF `##contig=<ID=...,length=...>`, CSI max bin, or TBI linear index.
        let t = self
            .itext
            .iter()
            .map(|(_, tb)| {
                let hdr_len = tb
                    .meta
                    .iter()
                    .find_map(|m| {
                        let rest = m.strip_prefix("##contig=")?;
                        let mut id = None;
                        let mut len = None;
                        for part in rest.split(['<', ',', '>']) {
                            if let Some(v) = part.strip_prefix("ID=") {
                                id = Some(v);
                            } else if let Some(v) = part.strip_prefix("length=") {
                                len = v.parse::<u64>().ok();
                            }
                        }
                        if id == Some(c) { len } else { None }
                    })
                    .unwrap_or(0);
                let idx_len = tb
                    .tbi
                    .names
                    .iter()
                    .position(|n| n == c)
                    .map(|k| {
                        if let Some(csi) = &tb.csi {
                            modeldive_core::bio_index::csi_ref_max_coord(csi, k)
                        } else {
                            tb.tbi.bai.refs.get(k).map(|r| r.1.len() as u64 * 16384).unwrap_or(0)
                        }
                    })
                    .unwrap_or(0);
                hdr_len.max(idx_len)
            })
            .max()
            .unwrap_or(0);
        v.max(f).max(t)
    }

    fn reference(&self) -> Option<&str> {
        self.refs.iter().find(|r| r.0 == self.chrom).map(|r| r.1.as_str())
    }

    fn clamp(&mut self) {
        let len = self.len_of(&self.chrom).max(1) as f64;
        let w = (self.end - self.start).clamp(20.0f64.min(len), len);
        self.start = self.start.clamp(0.0, (len - w).max(0.0));
        self.end = self.start + w;
    }

    /// Zoom by `f` (< 1 zooms in) around genome position `at`.
    pub fn zoom(&mut self, f: f64, at: f64) {
        let (a, b) = (at - (at - self.start) * f, at + (self.end - at) * f);
        self.start = a;
        self.end = b;
        self.clamp();
    }

    /// Go to a gene name (any Name/ID/gene_name/gene_id attribute, case-insensitive) or a locus
    /// `chrom:start-end` / `chrom:pos` / `chrom` (1-based, commas allowed).
    pub fn go(&mut self, q: &str) -> Result<String, String> {
        let q = q.trim().replace(',', "");
        if q.is_empty() {
            return Err(tr("Type a gene name or a locus such as chr1:100-200"));
        }
        let ql = q.to_ascii_lowercase();
        if let Some(f) = self.feats.iter().find(|f| f.attrs.iter().any(|(k, v)| matches!(k.as_str(), "Name" | "ID" | "gene_name" | "gene_id" | "name") && v.to_ascii_lowercase() == ql)) {
            let pad = ((f.end - f.start) as f64 * 0.1).max(10.0);
            self.chrom = f.seqid.clone();
            self.start = f.start as f64 - 1.0 - pad;
            self.end = f.end as f64 + pad;
            self.clamp();
            return Ok(self.locus());
        }
        let (c, rest) = match q.split_once(':') {
            Some((c, r)) => (c.to_string(), Some(r.to_string())),
            None => (q.clone(), None),
        };
        if !self.chroms().contains(&c) {
            return Err(trf("Nothing called '{}' here", &[&q]));
        }
        self.chrom = c;
        match rest {
            None => {
                self.start = 0.0;
                self.end = self.len_of(&self.chrom) as f64;
            }
            Some(r) => {
                let (a, b) = match r.split_once('-') {
                    Some((a, b)) => (a.parse::<f64>().map_err(|_| tr("Bad start"))?, b.parse::<f64>().map_err(|_| tr("Bad end"))?),
                    None => {
                        let p = r.parse::<f64>().map_err(|_| tr("Bad position"))?;
                        (p - 30.0, p + 30.0)
                    }
                };
                self.start = a - 1.0;
                self.end = b;
            }
        }
        self.clamp();
        Ok(self.locus())
    }

    pub fn locus(&self) -> String {
        format!("{}:{}-{}", self.chrom, self.start.round() as u64 + 1, self.end.round() as u64)
    }

    pub fn data(&self) -> Json {
        let reads = self.sam.as_ref().map(|s| s.recs.iter().filter(|r| overlaps(r, &self.chrom, self.start, self.end)).count()).unwrap_or(0);
        let bam_idx = self.ibam.as_ref().map(|b| {
            Json::from(if b.csi.is_some() {
                if b.from_file { "csi file" } else { "built csi" }
            } else if b.from_file {
                "bai file"
            } else {
                "built"
            })
        }).unwrap_or(Json::Null);
        let cram_idx = self.icram.as_ref().map(|c| Json::from(if c.from_file { "crai file" } else { "built" })).unwrap_or(Json::Null);
        let text_idx = Json::Array(
            self.itext
                .iter()
                .map(|t| {
                    let how = if t.1.csi.is_some() {
                        if t.1.from_file { "csi file" } else { "built csi" }
                    } else if t.1.from_file {
                        "tbi file"
                    } else {
                        "built"
                    };
                    Json::from(format!("{}:{how}", t.0))
                })
                .collect(),
        );
        obj! { "locus" => self.locus(), "chromosomes" => Json::Array(self.chroms().into_iter().map(Json::from).collect()), "reads_in_view" => reads,
            "variants_in_view" => self.vars.iter().filter(|v| v.chrom == self.chrom && (v.pos as f64) > self.start && (v.pos as f64) <= self.end).count(),
            "features_in_view" => self.feats.iter().filter(|f| f.seqid == self.chrom && (f.end as f64) > self.start && (f.start as f64) <= self.end).count(), "demo" => self.demo,
            "indexed" => obj! { "bam" => bam_idx, "cram" => cram_idx, "text" => text_idx,
                "records_fetched" => self.fetched.0, "blocks_inflated" => self.fetched.1,
                "slices_decoded" => self.icram.as_ref().map(|c| Json::from(c.slices_decoded)).unwrap_or(Json::Null) } }
    }

    pub fn draw(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        if !self.has_data() {
            *self = Genome::demo();
        }
        self.refresh();
        if self.chrom.is_empty() {
            self.chrom = self.chroms().first().cloned().unwrap_or_default();
            self.end = self.len_of(&self.chrom) as f64;
        }
        // Toolbar: search, zoom, pan.
        let fw = (r.w * 0.36).clamp(180.0, 360.0);
        let entered = ui.text_field(id("bio-genome-q"), Rect::new(r.x, r.y, fw, 30.0), &mut self.query, &tr("Gene or chr:start-end"));
        let go = tr("Go");
        let gw = ui.button_width(&go);
        if ui.button(Rect::new(r.x + fw + 8.0, r.y, gw, 30.0), &go, ButtonKind::Primary) || entered {
            let q = self.query.clone();
            self.note = Some(match self.go(&q) {
                Ok(l) => l,
                Err(e) => format!("⚠ {e}"),
            });
        }
        let mut x = r.x + fw + gw + 20.0;
        let mid = (self.start + self.end) / 2.0;
        for (lab, tip, act) in [("−", tr("Zoom out"), 0u8), ("+", tr("Zoom in"), 1), ("◀", tr("Pan left"), 2), ("▶", tr("Pan right"), 3), ("⤢", tr("Whole chromosome"), 4)] {
            let b = Rect::new(x, r.y, 32.0, 30.0);
            if ui.button(b, lab, ButtonKind::Normal) {
                let w = self.end - self.start;
                match act {
                    0 => self.zoom(2.0, mid),
                    1 => self.zoom(0.5, mid),
                    2 => {
                        self.start -= w * 0.4;
                        self.end -= w * 0.4;
                        self.clamp();
                    }
                    3 => {
                        self.start += w * 0.4;
                        self.end += w * 0.4;
                        self.clamp();
                    }
                    _ => {
                        self.start = 0.0;
                        self.end = self.len_of(&self.chrom) as f64;
                    }
                }
            }
            ui.tooltip(b, tip);
            x += 36.0;
        }
        if self.demo {
            let bw = ui.badge(x + 8.0, r.y + 5.0, &tr("Demo"), t.warning);
            // Where the data comes from is said on hover, not in a line of its own.
            ui.tooltip(Rect::new(x + 8.0, r.y + 5.0, bw, 20.0), tr("Showing built-in demo genome (chr1) — open a FASTA, SAM/BAM/CRAM, VCF or GFF/BED file in the Files tab to inspect your own data."));
            x += bw + 12.0;
        }
        let info = format!("{}  ·  {} bp", self.locus(), (self.end - self.start).round());
        ui.label(Rect::new(x + 8.0, r.y + 6.0, (r.right() - x - 8.0).max(0.0), 18.0), &info, 12.5, Font::Mono, t.ink2);
        let mut y = r.y + 40.0;
        if let Some(n) = &self.note {
            ui.label(Rect::new(r.x, y, r.w, 16.0), n, 11.5, Font::Regular, if n.starts_with('⚠') { t.critical } else { t.muted });
            y += 18.0;
        }
        // The tracks stand on one ground, like every picture of this view.
        let ground = Rect::new(r.x, y, r.w, (r.bottom() - y).max(0.0));
        crate::components::stagecraft::ground(ui, ground);
        let r = ground.pad(12.0, 0.0, 12.0, 8.0);
        y += 12.0;
        let gutter = 124.0;
        let tr_ = Rect::new(r.x + gutter, y, r.w - gutter, r.bottom() - y);
        let span = (self.end - self.start).max(1.0);
        let sx = tr_.w as f64 / span;
        // Positions use this frame's window; changes made by input below show from the next frame.
        let st = self.start;
        let gx = |p: f64| tr_.x + ((p - st) * sx) as f32;
        let chrom_len = self.len_of(&self.chrom).max(1) as f64;

        // Ideogram: whole chromosome with the window.
        let ide = Rect::new(tr_.x, y, tr_.w, 12.0);
        ui.canvas.fill_round_rect(ide, 6.0, t.inset);
        let wx0 = ide.x + (self.start / chrom_len) as f32 * ide.w;
        let ww = ((span / chrom_len) as f32 * ide.w).max(3.0);
        ui.canvas.fill_round_rect(Rect::new(wx0, ide.y, ww, ide.h), 6.0, t.series.with_alpha(0.55));
        if ui.clicked(ide) {
            let c = (ui.input.mouse.0 - ide.x) as f64 / ide.w as f64 * chrom_len;
            self.start = c - span / 2.0;
            self.end = c + span / 2.0;
            self.clamp();
        }
        side(ui, r.x, y - 2.0, &self.chrom, t.ink2);
        y += 20.0;

        // Ruler.
        let step = nice_step(span / 8.0);
        let first = (self.start / step).ceil() * step;
        ui.canvas.line(tr_.x, y + 16.0, tr_.right(), y + 16.0, 1.0, t.axis);
        let mut p = first;
        while p < self.end {
            let xx = gx(p);
            ui.canvas.line(xx, y + 10.0, xx, y + 16.0, 1.0, t.axis);
            let lab = fmt_ruler(p as u64 + 1, step);
            let lw = ui.text_width(&lab, 10.0, Font::Regular) + 2.0;
            ui.label(Rect::new(xx - lw / 2.0, y - 4.0, lw, 14.0), &lab, 10.0, Font::Regular, t.muted);
            p += step;
        }
        y += 24.0;

        let body = Rect::new(tr_.x, y, tr_.w, tr_.bottom() - y);
        // Interaction over the tracks: drag pans, wheel / pinch zooms at the cursor, double-click zooms in.
        let (mx, _) = ui.input.mouse;
        let hover = ui.hover(body);
        if ui.input.pressed && hover {
            self.drag = Some(mx);
        }
        if let Some(px) = self.drag {
            if ui.input.down {
                let d = (mx - px) as f64 / sx;
                self.start -= d;
                self.end -= d;
                self.clamp();
                self.drag = Some(mx);
            } else {
                self.drag = None;
            }
        }
        let at = self.start + (mx - tr_.x) as f64 / sx;
        if hover {
            let z = ui.input.scroll.1 * 0.01 + ui.input.zoom;
            if z != 0.0 {
                self.zoom((1.0 - z as f64).clamp(0.5, 2.0), at);
            }
            if ui.input.double {
                self.zoom(0.5, at);
            }
        }
        ui.canvas.push_clip(Rect::new(tr_.x, y, tr_.w, body.h));
        let bases = sx >= 7.0;

        // Reference sequence.
        if let Some(seq) = self.reference() {
            if bases {
                let s0 = self.start.floor().max(0.0) as usize;
                let s1 = (self.end.ceil() as usize).min(seq.len());
                for (k, c) in seq.as_bytes()[s0..s1].iter().enumerate() {
                    let xx = gx((s0 + k) as f64);
                    let w = sx as f32;
                    ui.canvas.fill_rect(Rect::new(xx + 0.5, y, (w - 1.0).max(1.0), 14.0), base_color(&t, *c).with_alpha(0.85));
                    if w >= 9.0 {
                        ui.label(Rect::new(xx, y, w, 14.0), &(*c as char).to_string(), 10.5, Font::Mono, t.on_accent);
                    }
                }
            } else {
                // GC content in 80 windows, as one line over its ground.
                let n = 80;
                let mut pts = Vec::with_capacity(n);
                for k in 0..n {
                    let a = (self.start + span * k as f64 / n as f64) as usize;
                    let b = ((self.start + span * (k + 1) as f64 / n as f64) as usize).min(seq.len()).max(a + 1);
                    let w = &seq.as_bytes()[a.min(seq.len())..b.min(seq.len())];
                    let gc = w.iter().filter(|c| matches!(c, b'G' | b'C' | b'g' | b'c')).count() as f32 / w.len().max(1) as f32;
                    pts.push((tr_.x + (k as f32 + 0.5) * tr_.w / n as f32, y + 14.0 * (1.0 - gc)));
                }
                ui.canvas.fill_under(&pts, y + 14.0, t.palette[2].with_alpha(0.22));
                ui.canvas.polyline(&pts, 1.6, t.palette[2]);
            }
            ui.canvas.pop_clip();
            side(ui, r.x, y, &if bases { tr("Reference") } else { tr("GC content") }, t.muted);
            y += 22.0;
        } else {
            ui.canvas.pop_clip();
        }

        // Annotations.
        let feats: Vec<&Feature> = self.feats.iter().filter(|f| f.seqid == self.chrom && (f.end as f64) > self.start && (f.start as f64 - 1.0) < self.end).collect();
        if !self.feats.is_empty() {
            ui.canvas.push_clip(Rect::new(tr_.x, y, tr_.w, 48.0));
            let mut rows: Vec<f32> = Vec::new();
            for f in feats.iter().take(400) {
                let x0 = gx(f.start as f64 - 1.0);
                let x1 = gx(f.end as f64).max(x0 + 2.0);
                let name = f.attr("Name").or(f.attr("gene_name")).or(f.attr("ID")).or(f.attr("gene_id")).or(f.attr("name")).unwrap_or(&f.kind).to_string();
                let nw = ui.text_width(&name, 10.5, Font::Regular) + 4.0;
                let row = rows.iter().position(|&e| e < x0).unwrap_or(rows.len());
                if row >= 2 {
                    continue;
                }
                if row == rows.len() {
                    rows.push(0.0);
                }
                rows[row] = x1.max(x0 + nw) + 4.0;
                let yy = y + row as f32 * 24.0;
                let c = if f.kind == "exon" || f.kind == "CDS" { t.palette[1] } else { t.palette[4] };
                ui.canvas.fill_round_rect(Rect::new(x0, yy + 2.0, x1 - x0, 10.0), 2.0, c);
                // Strand arrows.
                let mut ax = x0 + 8.0;
                while ax + 6.0 < x1 {
                    let (a, b) = if f.strand == '-' { (ax + 4.0, ax) } else { (ax, ax + 4.0) };
                    ui.canvas.line(a, yy + 4.0, b, yy + 7.0, 1.2, t.on_accent);
                    ui.canvas.line(b, yy + 7.0, a, yy + 10.0, 1.2, t.on_accent);
                    ax += 18.0;
                }
                ui.label(Rect::new(x0, yy + 12.0, nw, 12.0), &name, 10.5, Font::Regular, t.ink);
            }
            ui.canvas.pop_clip();
            side(ui, r.x, y, &tr("Annotations"), t.muted);
            y += 52.0;
        }

        // Variants.
        if !self.vars.is_empty() {
            ui.canvas.push_clip(Rect::new(tr_.x, y, tr_.w, 34.0));
            ui.canvas.line(tr_.x, y + 28.0, tr_.right(), y + 28.0, 1.0, t.grid);
            for v in self.vars.iter().filter(|v| v.chrom == self.chrom && (v.pos as f64) > self.start && (v.pos as f64 - 1.0) < self.end).take(5000) {
                let xx = gx(v.pos as f64 - 0.5);
                let c = match v.kind() {
                    "SNV" => t.palette[0],
                    "insertion" => t.good,
                    "deletion" => t.critical,
                    _ => t.muted,
                };
                let hom = v.samples.first().map(|s| s.starts_with("1/1") || s.starts_with("1|1")).unwrap_or(false);
                ui.canvas.line(xx, y + 10.0, xx, y + 28.0, 2.0, c);
                ui.canvas.fill_circle(xx, y + 8.0, if hom { 5.0 } else { 4.0 }, c);
                if !hom {
                    ui.canvas.fill_circle(xx, y + 8.0, 2.0, t.surface);
                }
                if sx > 2.0 {
                    let lab = format!("{}>{}", v.reff, v.alt.join(","));
                    let lw = ui.text_width(&lab, 10.0, Font::Mono) + 2.0;
                    ui.label(Rect::new(xx + 7.0, y + 2.0, lw, 12.0), &lab, 10.0, Font::Mono, t.ink2);
                }
            }
            ui.canvas.pop_clip();
            side(ui, r.x, y + 4.0, &tr("Variants"), t.muted);
            y += 38.0;
        }

        // Coverage and pileup.
        if let Some(sam) = &self.sam {
            let n = (tr_.w as usize / 2).max(10);
            let bins = window_coverage(sam, &self.chrom, self.start, self.end, n);
            let mx = bins.iter().cloned().fold(1.0, f64::max);
            let ch = 40.0;
            for (k, &b) in bins.iter().enumerate() {
                let h = (b / mx) as f32 * ch;
                ui.canvas.fill_rect(Rect::new(tr_.x + k as f32 * tr_.w / n as f32, y + ch - h, (tr_.w / n as f32).max(1.0), h), t.series.with_alpha(0.75));
            }
            side(ui, r.x, y, &tr("Coverage"), t.muted);
            ui.label(Rect::new(r.x, y + 16.0, gutter - 8.0, 14.0), &format!("0–{:.0}×", mx), 10.0, Font::Regular, t.muted);
            y += ch + 8.0;
            side(ui, r.x, y, &tr("Reads"), t.muted);
            let reff = self.reference().map(|s| s.as_bytes().to_vec());
            ui.canvas.push_clip(Rect::new(tr_.x, y, tr_.w, (r.bottom() - y).max(0.0)));
            let rh = if bases { 12.0 } else { 6.0 };
            let max_rows = ((r.bottom() - y) / (rh + 2.0)).max(1.0) as usize;
            let mut ends: Vec<f64> = Vec::new();
            let mut hidden = 0;
            let mut recs: Vec<&SamRec> = sam.recs.iter().filter(|x| overlaps(x, &self.chrom, self.start, self.end)).collect();
            recs.sort_by_key(|x| x.pos);
            // New reads land on the reference one after another, in the order they lie along it.
            let now = ui.input.time;
            let key = format!("{}|{}", self.chrom, sam.recs.len());
            if key != self.land.0 {
                self.land = (key, now);
            }
            let since = if now > 0.0 { now - self.land.1 } else { f64::MAX };
            if since < 1.6 {
                ui.state.animating = true;
            }
            let count = recs.len().clamp(1, 20_000) as f64;
            for (nth, rec) in recs.iter().take(20_000).enumerate() {
                let s = rec.pos as f64 - 1.0;
                let e = s + bio::ref_span(&rec.cigar).max(1) as f64;
                let row = match ends.iter().position(|&x| x <= s) {
                    Some(k) => k,
                    None if ends.len() < max_rows => {
                        ends.push(0.0);
                        ends.len() - 1
                    }
                    None => {
                        hidden += 1;
                        continue;
                    }
                };
                ends[row] = e + 1.0;
                let landed = ((since - nth as f64 / count * 1.0) / 0.45).clamp(0.0, 1.0) as f32;
                if landed <= 0.0 {
                    continue;
                }
                let ease = 1.0 - (1.0 - landed) * (1.0 - landed);
                let yy = y + row as f32 * (rh + 2.0) - (1.0 - ease) * 26.0;
                let rev = rec.flag & 16 != 0;
                let body = if rev { t.palette[3] } else { t.palette[0] };
                ui.canvas.fill_round_rect(Rect::new(gx(s), yy, (gx(e) - gx(s)).max(1.0), rh), (rh / 2.0).min(2.5), body.with_alpha(ease * if rec.mapq < 10 { 0.25 } else { 0.45 }));
                // Mismatches (and bases when zoomed in), deletions as lines, insertions as marks.
                let mut rp = s as usize;
                let mut qp = 0usize;
                for &(n, op) in &rec.cigar {
                    let n = n as usize;
                    match op {
                        'M' | '=' | 'X' => {
                            for k in 0..n {
                                let pos = rp + k;
                                if (pos as f64) < self.start - 1.0 || (pos as f64) > self.end {
                                    continue;
                                }
                                let b = rec.seq.as_bytes().get(qp + k).copied().unwrap_or(b'N');
                                let mism = reff.as_ref().and_then(|rf| rf.get(pos)).is_some_and(|&rb| !rb.eq_ignore_ascii_case(&b));
                                if mism || bases {
                                    let xx = gx(pos as f64);
                                    let w = (sx as f32).max(1.5);
                                    if mism {
                                        ui.canvas.fill_rect(Rect::new(xx, yy, w, rh), base_color(&t, b));
                                    }
                                    if bases && sx >= 9.0 {
                                        ui.label(Rect::new(xx, yy - 1.0, w, rh + 2.0), &(b as char).to_string(), 9.5, Font::Mono, if mism { t.on_accent } else { t.ink2 });
                                    }
                                }
                            }
                            rp += n;
                            qp += n;
                        }
                        'D' | 'N' => {
                            ui.canvas.fill_rect(Rect::new(gx(rp as f64), yy + rh / 2.0 - 0.5, (n as f64 * sx) as f32, 1.0), t.ink);
                            rp += n;
                        }
                        'I' => {
                            let xx = gx(rp as f64);
                            ui.canvas.fill_rect(Rect::new(xx - 1.0, yy - 1.0, 2.0, rh + 2.0), t.palette[5]);
                            qp += n;
                        }
                        'S' => qp += n,
                        _ => {}
                    }
                }
            }
            ui.canvas.pop_clip();
            if hidden > 0 {
                ui.label(Rect::new(r.x, y + 16.0, gutter - 8.0, 28.0), &trf("+{} more", &[&hidden]), 10.0, Font::Regular, t.muted);
            }
        }
        // Hover position readout.
        if hover && !bases {
            ui.tooltip(body, format!("{}:{}", self.chrom, fmt_pos(at.max(0.0) as u64 + 1)));
        }
    }
}

/// Mean read depth in `n` equal bins across `chrom:[start, end)` (0-based), matching
/// `bio::coverage` (M/=/X ops) without allocating a chromosome-length array (works at 2 Gb+ loci).
pub fn window_coverage(sam: &Sam, chrom: &str, start: f64, end: f64, n: usize) -> Vec<f64> {
    let mut bins = vec![0.0; n.max(1)];
    let span = (end - start).max(1.0);
    let bw = span / bins.len() as f64;
    for r in sam.recs.iter().filter(|r| overlaps(r, chrom, start, end)) {
        let mut x = r.pos as f64 - 1.0;
        for &(len, op) in &r.cigar {
            let l = len as f64;
            if "M=X".contains(op) {
                let a = x.max(start);
                let b = (x + l).min(end);
                if a < b {
                    let k0 = (((a - start) / bw).floor() as isize).clamp(0, bins.len() as isize - 1) as usize;
                    let k1 = (((b - start) / bw).ceil() as isize).clamp(k0 as isize + 1, bins.len() as isize) as usize;
                    for (k, bin) in bins.iter_mut().enumerate().take(k1).skip(k0) {
                        let ba = start + k as f64 * bw;
                        let bb = ba + bw;
                        *bin += (b.min(bb) - a.max(ba)).max(0.0) / bw;
                    }
                }
            }
            if "MDN=X".contains(op) {
                x += l;
            }
        }
    }
    bins
}

fn overlaps(r: &SamRec, chrom: &str, a: f64, b: f64) -> bool {
    if r.rname != chrom || r.pos == 0 || r.flag & 4 != 0 {
        return false;
    }
    let s = r.pos as f64 - 1.0;
    let e = s + bio::ref_span(&r.cigar).max(1) as f64;
    s < b && e > a
}

fn side(ui: &mut Ui, x: f32, y: f32, s: &str, c: Color) {
    ui.label(Rect::new(x, y, 116.0, 14.0), s, 11.0, Font::Bold, c);
}

fn base_color(t: &modeldive_ui::Theme, b: u8) -> Color {
    match b.to_ascii_uppercase() {
        b'A' => t.good,
        b'C' => t.palette[0],
        b'G' => t.warning,
        b'T' => t.critical,
        _ => t.muted,
    }
}

fn nice_step(x: f64) -> f64 {
    let p = 10f64.powf(x.max(1.0).log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if p * m >= x {
            return p * m;
        }
    }
    p * 10.0
}

fn fmt_commas(p: u64) -> String {
    let s = p.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn fmt_ruler(p: u64, step: f64) -> String {
    if p >= 1_000_000 && step >= 10_000.0 {
        format!("{:.2} Mb", p as f64 / 1e6)
    } else if (10_000..1_000_000).contains(&p) && step >= 100.0 {
        format!("{:.1} kb", p as f64 / 1e3)
    } else {
        fmt_commas(p)
    }
}

fn fmt_pos(p: u64) -> String {
    if p >= 1_000_000 {
        format!("{:.2} Mb", p as f64 / 1e6)
    } else if p >= 10_000 {
        format!("{:.1} kb", p as f64 / 1e3)
    } else {
        p.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_search_and_zoom() {
        let mut g = Genome::demo();
        assert_eq!(g.vars.len(), 2, "the caller finds both planted SNVs");
        assert_eq!(g.go("BETA").unwrap(), "chr1:655-1195");
        assert_eq!(g.go("chr1:101-140").unwrap(), "chr1:101-140");
        g.zoom(0.5, 120.0);
        assert!((g.end - g.start - 20.0).abs() < 1e-9, "zoom stops at 20 bp");
        assert!(g.go("chr9:1-5").is_err());
        assert_eq!(g.go("chr1").unwrap(), "chr1:1-2000");
        let d = g.data();
        assert_eq!(d.get("variants_in_view").and_then(Json::as_i64), Some(2));
        assert!(d.get("reads_in_view").and_then(Json::as_i64).unwrap() > 500);
        // Windowed coverage works at gigabase coordinates without a chromosome-wide allocation.
        let far = Sam {
            refs: vec![("chr1".into(), 2_000_000_000)],
            recs: vec![SamRec { qname: "r0".into(), flag: 0, rname: "chr1".into(), pos: 1_000_000_001, mapq: 60, cigar: vec![(100, 'M')], seq: "A".repeat(100), qual: vec![30; 100], tags: vec![] }],
            ..Default::default()
        };
        let bins = window_coverage(&far, "chr1", 1_000_000_000.0, 1_000_000_200.0, 2);
        assert!((bins[0] - 1.0).abs() < 1e-9 && bins[1].abs() < 1e-9, "{bins:?}");
    }

    #[test]
    fn cram_opens_with_or_before_fasta() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../core/tests/bio_data/cram30");
        let cram = std::fs::read(dir.join("reads_browser.cram")).unwrap();
        let fa = std::fs::read(dir.join("ref_browser.fa")).unwrap();

        // Opening CRAM before FASTA flags missing ref, then opening FASTA resolves it automatically.
        let mut g = Genome::default();
        g.add_file("cram", &cram, &cram).unwrap();
        assert!(g.cram_missing_ref);
        assert_eq!(g.sam.as_ref().unwrap().recs.len(), 48);
        g.add_file("fasta", &fa, &fa).unwrap();
        assert!(!g.cram_missing_ref);
        assert!(!g.sam.as_ref().unwrap().recs[0].seq.contains('N'));

        // Opening FASTA first then CRAM resolves immediately.
        let mut g2 = Genome::default();
        g2.add_file("fasta", &fa, &fa).unwrap();
        g2.add_file("cram", &cram, &cram).unwrap();
        assert!(!g2.cram_missing_ref);
        assert_eq!(g2.sam.as_ref().unwrap().recs, g.sam.as_ref().unwrap().recs);
    }

    #[test]
    fn indexed_cram31_crai_and_csi_genome_browser() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../core/tests/bio_data/cram31_csi");
        let cram_path = dir.join("multi_slice_v31.cram").to_string_lossy().into_owned();
        let fa_bytes = std::fs::read(dir.join("ref_multi.fa")).unwrap();

        // 1. Indexed CRAM v3.1 + .crai: open before FASTA, jump to slice 4, verify slices_decoded < total_slices, then load FASTA.
        let mut g = Genome::default();
        let msg = g.open_indexed("cram", &cram_path).unwrap();
        assert!(msg.contains("CRAM v3.1") && msg.contains(".crai"), "{msg}");
        g.go("chr1:10150-10400").unwrap();
        g.refresh();
        let ic = g.icram.as_ref().unwrap();
        assert!(ic.slices_decoded > 0 && ic.slices_decoded < ic.crai.entries.len(), "decoded {} of {}", ic.slices_decoded, ic.crai.entries.len());
        assert!(g.cram_missing_ref);
        assert!(!g.sam.as_ref().unwrap().recs.is_empty());

        // Opening FASTA afterwards resolves indexed CRAM automatically.
        g.add_file("fasta", &fa_bytes, &fa_bytes).unwrap();
        assert!(!g.cram_missing_ref);
        assert!(!g.sam.as_ref().unwrap().recs[0].seq.contains('N'));
        let d = g.data();
        assert_eq!(d.at(&["indexed", "cram"]).and_then(Json::as_str), Some("crai file"));

        // 2. >512 Mb BAM+.csi & VCF.gz+.csi in Genome Browser at 1.5 Gb!
        let bam_path = dir.join("big_coord.bam").to_string_lossy().into_owned();
        let vcf_path = dir.join("big_coord.vcf.gz").to_string_lossy().into_owned();
        let mut g_csi = Genome::default();
        let bmsg = g_csi.open_indexed("bam", &bam_path).unwrap();
        assert!(bmsg.contains(".csi"), "{bmsg}");
        let vmsg = g_csi.open_indexed("vcf", &vcf_path).unwrap();
        assert!(vmsg.contains(".csi"), "{vmsg}");
        g_csi.go("chrGiant:1500000500-1500001500").unwrap();
        g_csi.refresh();
        let dc = g_csi.data();
        assert_eq!(dc.at(&["indexed", "bam"]).and_then(Json::as_str), Some("csi file"));
        assert!(dc.get("reads_in_view").and_then(Json::as_i64).unwrap() > 0);
        assert!(dc.get("variants_in_view").and_then(Json::as_i64).unwrap() > 0);
    }
}
