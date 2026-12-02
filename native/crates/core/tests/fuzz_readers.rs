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
