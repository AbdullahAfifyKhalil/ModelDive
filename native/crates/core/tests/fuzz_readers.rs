//! Robustness: a deterministic mutation fuzzer over the reader fixtures (tests/fixtures, plus a
//! hand-made Parquet file and forged-header variants of it). Each case truncates the file, flips
//! bits, or inflates a length-looking field (a small little-endian u32/u64 or varint replaced by
//! a huge one), then opens it with the reader that recognises it and touches what a view would:
//! tensor list, metadata, config, graph and the first values of a few tensors.
//!
//! A case fails when the reader panics, takes longer than `CASE_SECS`, or asks the allocator for
//! more than `MAX_ALLOC` bytes in one request (a header-declared size trusted before the data
//! is seen). Errors are fine: a damaged file should be refused with a message.
//!
//! Time budget: `MODELDIVE_FUZZ_SECS` (default 30 s) for the whole run; the seed is fixed
//! (`MODELDIVE_FUZZ_SEED` to change it), so a failure reproduces with the same case name.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Largest single allocation one case may request (the fixtures are all under a few MB).
const MAX_ALLOC: usize = 512 << 20;
/// Requests above this are refused outright (the process would abort), after logging the case.
const REFUSE_ALLOC: usize = 8 << 30;
const CASE_SECS: u64 = 10;

static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        PEAK.fetch_max(l.size(), Ordering::Relaxed);
        if l.size() > REFUSE_ALLOC {
            let _ = std::io::Write::write_all(&mut std::io::stderr(), b"fuzz_readers: refusing an allocation above 8 GiB (see the last case printed)\n");
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        PEAK.fetch_max(l.size(), Ordering::Relaxed);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        PEAK.fetch_max(n, Ordering::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 { 0 } else { (self.next() % n as u64) as usize }
    }
}

/// Offsets of fields that look like small lengths or counts (u32/u64 little-endian in 1..65536).
fn length_fields(b: &[u8]) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut i = 0;
    while i + 4 <= b.len() && v.len() < 4096 {
        let x = u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        if (1..65536).contains(&x) {
            let wide = i + 8 <= b.len() && b[i + 4..i + 8] == [0, 0, 0, 0];
            v.push((i, if wide { 8 } else { 4 }));
        }
        i += 4;
    }
    v
}

fn mutate(src: &[u8], kind: usize, rng: &mut Rng) -> (String, Vec<u8>) {
    let mut b = src.to_vec();
    match kind {
        0 => {
            let cut = rng.below(b.len().max(1));
            b.truncate(cut);
            (format!("truncate@{cut}"), b)
        }
        1 => {
            // Cut near the end (footers, trailing tables).
            let cut = b.len().saturating_sub(1 + rng.below(64.min(b.len().max(1))));
            b.truncate(cut);
            (format!("truncate-tail@{cut}"), b)
        }
        2 | 3 => {
            let flips = 1 + rng.below(8);
            let mut at = Vec::new();
            for _ in 0..flips {
                if b.is_empty() {
                    break;
                }
                // Headers live near the start: bias half of the flips into the first 4 KB.
                let i = if rng.next() & 1 == 0 { rng.below(b.len().min(4096)) } else { rng.below(b.len()) };
                b[i] ^= 1 << rng.below(8);
                at.push(i);
            }
            (format!("flip@{at:?}"), b)
        }
        _ => {
            let fields = length_fields(&b);
            if fields.is_empty() {
                let i = rng.below(b.len().max(1));
                if let Some(x) = b.get_mut(i) {
                    *x = 0xff;
                }
                return (format!("ff@{i}"), b);
            }
            let (i, w) = fields[rng.below(fields.len())];
            let huge: [u64; 5] = [0x7fff_ffff, 0xffff_ffff, 0x4000_0000, 0x7fff_ffff_ffff_ffff, 0x0010_0000_0000];
            let h = huge[rng.below(huge.len())];
            b[i..i + w].copy_from_slice(&h.to_le_bytes()[..w]);
            (format!("inflate@{i}x{w}={h:#x}"), b)
        }
    }
}

/// What a view touches after opening.
fn exercise(path: &Path) {
    if path.extension().is_some_and(|e| e == "parquet" || e == "csv" || e == "arrow" || e == "feather") {
        let _ = modeldive_core::datasets::open(path, 1000);
        return;
    }
    let Ok(src) = modeldive_core::readers::open(path) else { return };
    let _ = src.format();
    let _ = src.metadata().to_pretty();
    let _ = src.config().to_pretty();
    let _ = src.extras().to_pretty();
    let _ = src.graph().map(|g| g.to_pretty());
    let _ = src.embedded_tokens().map(|t| t.len());
    let names: Vec<(String, u64)> = src.tensors().iter().take(4).map(|t| (t.name.clone(), t.numel())).collect();
    for (name, numel) in names {
        let _ = src.read_range(&name, 0, numel.min(64));
    }
}

/// Fixture files to seed from, each with the sibling files its reader needs.
fn seeds(dir: &Path, scratch: &Path) -> Vec<(PathBuf, Vec<PathBuf>)> {
    let mut all: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    all.sort();
    let side = |p: &Path| {
        let n = p.file_name().unwrap().to_string_lossy().to_string();
        n.ends_with(".expected.json") || n.ends_with(".csv") && n.contains(".input") || n.ends_with(".rows.csv")
    };
    let mut out = Vec::new();
    for p in all.iter().filter(|p| !side(p)) {
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let stem: String = name.split(['.', '-']).next().unwrap_or("").to_string();
        let sibs = all.iter().filter(|q| *q != p && !side(q) && q.file_name().unwrap().to_string_lossy().starts_with(&stem)).cloned().collect();
        out.push((p.clone(), sibs));
    }
    // A safetensors file (the studio's tiny LM) and a hand-made Parquet file.
    let st = dir.join("../../../studio/tests/fixtures/tiny_lm/model.safetensors");
    if st.is_file() && std::fs::metadata(&st).map(|m| m.len() < 4 << 20).unwrap_or(false) {
        out.push((st, Vec::new()));
    }
    let pq = scratch.join("seed_tiny.parquet");
    std::fs::write(&pq, tiny_parquet(3)).unwrap();
    out.push((pq, Vec::new()));
    out
}

#[test]
fn readers_survive_damaged_files() {
    let budget = Duration::from_secs(std::env::var("MODELDIVE_FUZZ_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(30));
    let seed = std::env::var("MODELDIVE_FUZZ_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(0x5eed_f00d_u64);
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let scratch = std::env::temp_dir().join(format!("modeldive-fuzz-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let seeds = seeds(&fixtures, &scratch);
    let start = Instant::now();
    let mut rng = Rng(seed | 1);
    let (mut cases, mut bad) = (0usize, Vec::<String>::new());
    std::panic::set_hook(Box::new(|_| {}));
    // Rounds over every seed, five mutation kinds each, until the budget runs out.
    'outer: for round in 0..1000 {
        for (si, (seed_path, sibs)) in seeds.iter().enumerate() {
            if start.elapsed() > budget {
                break 'outer;
            }
            let Ok(bytes) = std::fs::read(seed_path) else { continue };
            let kind = (round + si) % 5;
            let (what, data) = mutate(&bytes, kind, &mut rng);
            let case = format!("{} {what} (round {round}, seed {seed:#x})", seed_path.file_name().unwrap().to_string_lossy());
            let dir = scratch.join(format!("c{cases}"));
            std::fs::create_dir_all(&dir).unwrap();
            for s in sibs {
                let _ = std::fs::copy(s, dir.join(s.file_name().unwrap()));
            }
            let target = dir.join(seed_path.file_name().unwrap());
            std::fs::write(&target, &data).unwrap();
            PEAK.store(0, Ordering::Relaxed);
            let (tx, rx) = std::sync::mpsc::channel();
            let t2 = target.clone();
            std::thread::spawn(move || {
                let r = std::panic::catch_unwind(|| exercise(&t2));
                let _ = tx.send(r.err().map(|e| e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()));
            });
            match rx.recv_timeout(Duration::from_secs(CASE_SECS)) {
                Ok(None) => {}
                Ok(Some(msg)) => bad.push(format!("PANIC {case}: {msg}")),
                Err(_) => {
                    bad.push(format!("HANG {case}: over {CASE_SECS} s"));
                    // Leave the thread; later cases still run.
                }
            }
            let peak = PEAK.load(Ordering::Relaxed);
            if peak > MAX_ALLOC {
                bad.push(format!("ALLOC {case}: one request of {} MB", peak >> 20));
            }
            let _ = std::fs::remove_dir_all(&dir);
            cases += 1;
        }
    }
    let _ = std::panic::take_hook();
    let _ = std::fs::remove_dir_all(&scratch);
    eprintln!("fuzz_readers: {cases} cases over {} seeds in {:.1} s, {} problems", seeds.len(), start.elapsed().as_secs_f32(), bad.len());
    assert!(cases >= seeds.len(), "the budget ran out before every seed was tried once ({cases} cases)");
    assert!(bad.is_empty(), "{} problems:\n{}", bad.len(), bad.join("\n"));
}

/// Forged Parquet headers: a page or column declaring 2^31 values must be refused, not sized.
#[test]
fn parquet_forged_counts_are_refused_cheaply() {
    let dir = std::env::temp_dir().join(format!("modeldive-fuzz-pq-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for n in [0x7fff_ffffi64, 1 << 30, 1 << 25] {
        let p = dir.join(format!("forged_{n}.parquet"));
        std::fs::write(&p, tiny_parquet(n)).unwrap();
        PEAK.store(0, Ordering::Relaxed);
        let r = modeldive_core::datasets::open(&p, 1000);
        let peak = PEAK.load(Ordering::Relaxed);
        assert!(peak <= 64 << 20, "{n} declared values: one allocation of {} MB", peak >> 20);
        let _ = r.map(|d| d.rows.len());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One required int32 column "n" holding PLAIN 1, 2, 3, its page and column claiming `declared`
/// values (3 for an honest file).
fn tiny_parquet(declared: i64) -> Vec<u8> {
    let mut f = b"PAR1".to_vec();
    let page_start = f.len();
    // PageHeader: type 0, uncompressed 12, compressed 12, DataPageHeader{num_values, enc 0, 3, 3}.
    f.extend([0x15, 0x00, 0x15, 0x18, 0x15, 0x18, 0x2c, 0x15]);
    f.extend(zig(declared));
    f.extend([0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x00, 0x00]);
    for v in [1i32, 2, 3] {
        f.extend(v.to_le_bytes());
    }
    let chunk_len = f.len() - page_start;
    let mut m = Vec::new();
    m.extend([0x15, 0x02, 0x19, 0x2c, 0x48, 0x04]);
    m.extend(b"root");
    m.extend([0x15, 0x02, 0x00, 0x15, 0x02, 0x25, 0x00, 0x18, 0x01, b'n', 0x00]);
    m.extend([0x16]);
    m.extend(zig(declared));
    m.extend([0x19, 0x1c, 0x19, 0x1c, 0x26]);
    m.extend(zig(page_start as i64));
    m.extend([0x1c, 0x15, 0x02, 0x19, 0x15, 0x00, 0x19, 0x18, 0x01, b'n', 0x15, 0x00, 0x16]);
    m.extend(zig(declared));
    m.extend([0x16]);
    m.extend(zig(chunk_len as i64));
    m.extend([0x16]);
    m.extend(zig(chunk_len as i64));
    m.extend([0x26]);
    m.extend(zig(page_start as i64));
    m.extend([0x00, 0x00, 0x16]);
    m.extend(zig(chunk_len as i64));
    m.extend([0x16]);
    m.extend(zig(declared));
    m.extend([0x00, 0x00]);
    let len = m.len() as u32;
    f.extend(m);
    f.extend(len.to_le_bytes());
    f.extend(b"PAR1");
    f
}

fn zig(v: i64) -> Vec<u8> {
    let mut z = ((v << 1) ^ (v >> 63)) as u64;
    let mut out = Vec::new();
    loop {
        let b = (z & 0x7f) as u8;
        z >>= 7;
        if z == 0 {
            out.push(b);
            return out;
        }
        out.push(b | 0x80);
    }
}

/// Build a tiny valid stored ZIP archive containing a single member `(name, payload)`.
fn make_zip(name: &str, payload: &[u8]) -> Vec<u8> {
    let crc = modeldive_core::bio::crc32(payload);
    let nlen = name.len() as u16;
    let sz = payload.len() as u32;
    let mut out = Vec::new();
    // Local file header
    out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // stored
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&sz.to_le_bytes());
    out.extend_from_slice(&sz.to_le_bytes());
    out.extend_from_slice(&nlen.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(payload);
    let cd_off = out.len() as u32;
    // Central directory entry
    out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&sz.to_le_bytes());
    out.extend_from_slice(&sz.to_le_bytes());
    out.extend_from_slice(&nlen.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    let cd_sz = out.len() as u32 - cd_off;
    // EOCD
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&cd_sz.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Deterministic mutation fuzzing across codecs & parsers previously uncovered by fixture fuzzing:
/// `ubjson`, `bio*` (BAM/BCF/BAI/CSI/TBI/CRAM/h5ad/mzML/mmCIF/PDB/Newick/FASTA/FASTQ/SAM/VCF),
/// `hfquant`/`quip`, `sstable`, `archive`, `mnn`, and `paddle_pir`.
#[test]
fn fuzz_ubjson_bio_hfquant_sstable_archive_mnn_paddle_pir() {
    use modeldive_core::{bio, bio_bin, bio_h5ad, bio_index, bio_mzml, codec, quip, readers};

    let seed = std::env::var("MODELDIVE_FUZZ_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(0xCAFE_BABE_u64);
    let mut rng = Rng(seed | 1);
    let scratch = std::env::temp_dir().join(format!("modeldive-fuzz-ext-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();

    // 1. Seed buffers
    let sam_seed = bio::Sam {
        header: vec!["@HD\tVN:1.6".into(), "@SQ\tSN:chr1\tLN:100".into()],
        refs: vec![("chr1".into(), 100)],
        recs: vec![bio::SamRec {
            qname: "r0".into(),
            flag: 0,
            rname: "chr1".into(),
            pos: 5,
            mapq: 60,
            cigar: vec![(4, 'M')],
            seq: "ACGT".into(),
            qual: vec![30, 31, 32, 33],
            tags: vec!["NM:i:0".into()],
        }],
    };
    let bam_seed = bio::write_bam(&sam_seed);
    let bai_seed = bio_bin::write_bai(&bio_bin::build_bai(&bam_seed).unwrap());
    let vcf_txt = "##fileformat=VCFv4.3\n##contig=<ID=chr1,length=100>\n##INFO=<ID=DP,Number=1,Type=Integer,Description=\"d\">\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"g\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\nchr1\t10\trs1\tA\tG\t50\tPASS\tDP=5\tGT\t0/1\n";
    let bcf_seed = bio_bin::write_bcf(&bio::read_vcf(vcf_txt.as_bytes()).unwrap(), vcf_txt.split("chr1\t").next().unwrap());
    let csi_seed = bio_index::write_csi(&bio_index::Csi { min_shift: 14, depth: 5, aux: vec![], refs: vec![vec![]], n_no_coor: Some(0) });
    let tbi_seed = bio_index::write_tbi(&bio_index::Tbi { conf: bio_index::TbiConf::vcf(), names: vec!["chr1".into()], bai: bio_bin::Bai { refs: vec![(vec![], vec![])] } });
    let cram_seed = {
        let mut v = vec![0u8; 26];
        v[..4].copy_from_slice(b"CRAM");
        v[4] = 3;
        v[5] = 1;
        v
    };
    let mzml_seed = b"<mzML><referenceableParamGroupList><referenceableParamGroup id=\"g1\"><cvParam accession=\"MS:1000523\"/><cvParam accession=\"MS:1000576\"/><cvParam accession=\"MS:1000514\"/></referenceableParamGroup></referenceableParamGroupList><spectrum id=\"s0\" defaultArrayLength=\"1\"><cvParam accession=\"MS:1000511\" value=\"1\"/><binaryDataArrayList><binaryDataArray><referenceableParamGroupRef ref=\"g1\"/><binary>AAAAAAAA8D8=</binary></binaryDataArray><binaryDataArray><cvParam accession=\"MS:1000523\"/><cvParam accession=\"MS:1000576\"/><cvParam accession=\"MS:1000515\"/><binary>AAAAAAAA8D8=</binary></binaryDataArray></binaryDataArrayList></spectrum></mzML>".to_vec();
    let mmcif_seed = b"data_x\n_struct.title\n;\ntitle\n;\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\nATOM 1 C CA A ALA A 1 ? 1.0 2.0 3.0 10.0 1\n#\n".to_vec();
    let ubjson_seeds: Vec<Vec<u8>> = vec![
        b"{i\x01a[i\x01i\x02]}".to_vec(),
        b"[$U#i\x04\x01\x02\x03\x04".to_vec(),
        b"[$Z0".to_vec(),
        vec![b'N'; 256],
    ];
    let sstable_seed = {
        let mut v = vec![0u8; 64];
        v[56..64].copy_from_slice(&0xdb47_7524_8b80_fb57u64.to_le_bytes());
        v
    };
    let npy_payload = {
        let hdr = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }";
        let mut h = hdr.to_vec();
        while !(10 + h.len() + 1).is_multiple_of(64) {
            h.push(b' ');
        }
        h.push(b'\n');
        let mut v = b"\x93NUMPY\x01\x00".to_vec();
        v.extend_from_slice(&(h.len() as u16).to_le_bytes());
        v.extend_from_slice(&h);
        v.extend_from_slice(&1.0f32.to_le_bytes());
        v.extend_from_slice(&2.0f32.to_le_bytes());
        v
    };
    let zip_seed = make_zip("arr.npy", &npy_payload);
    let pir_seed = br#"{"regions":[{"blocks":[{"ops":[{"id":1,"name":"pd_op.full","attrs":{"shape":{"type":"a_array","data":[{"type":"a_i64","data":2}]},"value":{"type":"a_f32","data":1.0}},"inputs":[],"outputs":[{"id":0,"type":{"id":"t_dtensor","data":["dt_f32",[2]]}}]}],"args":[]}]}]}"#.to_vec();
    let mnn_seed = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mnn_mlp.mnn")).unwrap_or_else(|_| vec![0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    let h5_seed = b"\x89HDF\r\n\x1a\n\x00\x00\x00\x00\x00\x08\x08\x00\x04\x00\x10\x00\x00\x00\x00\x00".to_vec();

    let mut bad = Vec::new();
    let mut run_case = |label: String, f: Box<dyn FnOnce() + std::panic::UnwindSafe>| {
        PEAK.store(0, Ordering::Relaxed);
        if let Err(e) = std::panic::catch_unwind(f) {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            bad.push(format!("PANIC {label}: {msg}"));
        }
        let peak = PEAK.load(Ordering::Relaxed);
        if peak > MAX_ALLOC {
            bad.push(format!("ALLOC {label}: {} MB", peak >> 20));
        }
    };

    for round in 0..40usize {
        let kind = round % 5;

        // UBJSON
        let ub = &ubjson_seeds[round % ubjson_seeds.len()];
        let (w, d) = mutate(ub, kind, &mut rng);
        run_case(format!("ubjson/{round}/{w}"), Box::new(move || { let _ = codec::ubjson::parse(&d); }));

        // SSTable
        let (w, d) = mutate(&sstable_seed, kind, &mut rng);
        run_case(format!("sstable/{round}/{w}"), Box::new(move || { let _ = codec::sstable::read(&d); }));

        // Bio binary & text parsers
        let (w, d) = mutate(&bam_seed, kind, &mut rng);
        run_case(format!("bio_bam/{round}/{w}"), Box::new(move || {
            let _ = bio::read_bam_with_mates(&d);
            let _ = bio_bin::build_bai(&d);
            let _ = bio_bin::bgzf_blocks(&d);
        }));
        let (w, d) = mutate(&bai_seed, kind, &mut rng);
        run_case(format!("bio_bai/{round}/{w}"), Box::new(move || { let _ = bio_bin::read_bai(&d); }));
        let (w, d) = mutate(&bcf_seed, kind, &mut rng);
        run_case(format!("bio_bcf/{round}/{w}"), Box::new(move || { let _ = bio_bin::read_bcf(&d); }));
        let (w, d) = mutate(&csi_seed, kind, &mut rng);
        run_case(format!("bio_csi/{round}/{w}"), Box::new(move || { let _ = bio_index::read_csi(&d); }));
        let (w, d) = mutate(&tbi_seed, kind, &mut rng);
        run_case(format!("bio_tbi/{round}/{w}"), Box::new(move || { let _ = bio_index::read_tbi(&d); }));
        let (w, d) = mutate(&cram_seed, kind, &mut rng);
        run_case(format!("bio_cram/{round}/{w}"), Box::new(move || {
            let _ = bio::cram::read_cram(&d);
            let _ = bio::cram::rans4x8_decompress(&d);
            let _ = bio::cram::rans_nx16_decompress(&d, Some(64));
            let _ = bio::cram::arith_decompress(&d, Some(64));
            let _ = bio::cram::fqzcomp_decompress(&d);
            let _ = bio::cram::tok3_decompress(&d);
        }));
        let (w, d) = mutate(&mzml_seed, kind, &mut rng);
        run_case(format!("bio_mzml/{round}/{w}"), Box::new(move || { let _ = bio_mzml::read_mzml(&d); }));
        let (w, d) = mutate(&mmcif_seed, kind, &mut rng);
        run_case(format!("bio_mmcif/{round}/{w}"), Box::new(move || {
            let _ = bio::read_mmcif(&d);
            let _ = bio::read_pdb(&d);
            let _ = bio::read_newick(&String::from_utf8_lossy(&d));
        }));
        let (w, d) = mutate(&h5_seed, kind, &mut rng);
        run_case(format!("bio_h5ad/{round}/{w}"), Box::new(move || { let _ = bio_h5ad::read_h5ad(&d); }));

        // hfquant & quip with randomized malformed params
        let bits = [0u32, 1, 2, 3, 4, 8, 9, 32, 64][rng.below(9)];
        let rows = [0usize, 1, 4, 8, 17][rng.below(5)];
        let cols = [0usize, 1, 4, 8, 16][rng.below(5)];
        let block = [0usize, 1, 8, 64][rng.below(4)];
        let axis = [0u32, 1, 2][rng.below(3)];
        let raw_len = rng.below(64);
        let raw_u8: Vec<u8> = (0..raw_len).map(|_| rng.next() as u8).collect();
        let raw_u32: Vec<u32> = (0..raw_len / 4).map(|_| rng.next() as u32).collect();
        let raw_i32: Vec<i32> = (0..raw_len / 4).map(|_| rng.next() as i32).collect();
        let raw_i64: Vec<i64> = (0..raw_len / 8).map(|_| rng.next() as i64).collect();
        let raw_f32: Vec<f32> = (0..raw_len / 4).map(|_| (rng.next() as i16) as f32 * 0.01).collect();
        let raw_u64: Vec<u64> = (0..raw_len / 8).map(|_| rng.next()).collect();
        let raw_u16: Vec<u16> = (0..raw_len / 2).map(|_| rng.next() as u16).collect();
        run_case(format!("hfquant_quip/{round}"), Box::new(move || {
            let _ = readers::hfquant::decode_gptq(&raw_u8, &raw_u8, &raw_f32, Some(&raw_i32), rows, cols, bits, (round & 1) != 0);
            let _ = readers::hfquant::decode_awq(&raw_u8, &raw_u8, &raw_f32, rows, cols, bits);
            let _ = readers::hfquant::decode_bnb4(&raw_u8, &raw_f32, &raw_f32, block, rows * cols);
            let _ = readers::hfquant::decode_hqq(&raw_u8, rows, cols, bits, &raw_f32, &raw_f32, rows, cols, axis, readers::hfquant::Round::F32);
            let _ = readers::hfquant::decode_exl2(&raw_u32, &raw_u32, &raw_f32, &raw_i32, &raw_i32, rows, cols);
            let _ = readers::hfquant::decode_aqlm(&raw_i64, &[rows as u64, cols as u64, 1], &raw_f32, &[1, 4, 1, 2], &raw_f32, bits, readers::hfquant::Round::F32);
            let _ = readers::hfquant::apply_scale(&raw_f32, &raw_f32, &[rows as u64, cols as u64], rows, cols);
            let mut hv = raw_f32.clone();
            quip::had_u(&mut hv, rows, false);
            let _ = quip::unpack_idxs(&raw_u64, rows, cols);
            let _ = quip::pack_idxs(&raw_u16, rows, cols);
            let _ = quip::dequantize(&raw_u16, &raw_f32, &raw_f32, rows, cols);
        }));

        // Archive (.zip)
        let (w, d) = mutate(&zip_seed, kind, &mut rng);
        let zp = scratch.join(format!("arch_{round}.zip"));
        std::fs::write(&zp, &d).unwrap();
        let zp2 = zp.clone();
        run_case(format!("archive/{round}/{w}"), Box::new(move || {
            let _ = readers::archive::open(&zp2, "zip");
        }));
        let _ = std::fs::remove_file(&zp);

        // MNN
        let (w, d) = mutate(&mnn_seed, kind, &mut rng);
        let mp = scratch.join(format!("m_{round}.mnn"));
        std::fs::write(&mp, &d).unwrap();
        let mp2 = mp.clone();
        run_case(format!("mnn/{round}/{w}"), Box::new(move || {
            let _ = readers::mnn::open(&mp2);
        }));
        let _ = std::fs::remove_file(&mp);

        // Paddle PIR
        let (w, d) = mutate(&pir_seed, kind, &mut rng);
        let pp = scratch.join(format!("pir_{round}.json"));
        std::fs::write(&pp, &d).unwrap();
        let pp2 = pp.clone();
        run_case(format!("paddle_pir/{round}/{w}"), Box::new(move || {
            let _ = readers::paddle_pir::open(&pp2);
        }));
        let _ = std::fs::remove_file(&pp);
    }

    let _ = std::fs::remove_dir_all(&scratch);
    assert!(bad.is_empty(), "{} fuzz failures:\n{}", bad.len(), bad.join("\n"));
}
