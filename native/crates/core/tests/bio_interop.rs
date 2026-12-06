//! Bioinformatics round three: our BAM / BAI / tabix / BCF readers against files written by an
//! independent code path (`native/.work/bio3/scripts/mk_interop.py`: Python stdlib zlib at level
//! 6 + struct, written from SAMv1 / tabix / VCFv4.3 §6, no ModelDive code). Skipped when the
//! fixtures are absent.

use modeldive_core::bio::{read_bam, ref_span};
use modeldive_core::bio_bin::{bam_fetch, build_bai, read_bai, read_bcf};
use modeldive_core::bio_index::{IndexedBam, Tabix, TbiConf};
use modeldive_core::Json;

fn dir() -> Option<std::path::PathBuf> {
    let d = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.work/bio3/interop");
    d.join("expect.json").exists().then_some(d)
}

#[test]
fn python_written_bam_bai_vcf_tbi_bcf() {
    let Some(d) = dir() else {
        eprintln!("skipped: run mk_interop.py first");
        return;
    };
    let ex = Json::parse(&std::fs::read_to_string(d.join("expect.json")).unwrap()).unwrap();
    let s = |j: &Json, k: &str| j.get(k).and_then(Json::as_str).unwrap().to_string();
    let n = |j: &Json, k: &str| j.get(k).and_then(Json::as_f64).unwrap();
    // BAM: every record, the first one field by field (deflate-compressed blocks from zlib).
    let bam = std::fs::read(d.join("py.bam")).unwrap();
    let sam = read_bam(&bam).unwrap();
    let eb = ex.get("bam").unwrap();
    assert_eq!(sam.recs.len() as f64, n(eb, "n"));
    let f = eb.get("first").unwrap();
    let r0 = &sam.recs[0];
    assert_eq!(r0.qname, s(f, "name"));
    assert_eq!(r0.pos as f64, n(f, "pos1"));
    assert_eq!(r0.flag as f64, n(f, "flag"));
    assert_eq!(r0.mapq as f64, n(f, "mapq"));
    assert_eq!(r0.seq, s(f, "seq"));
    assert_eq!(r0.cigar.iter().map(|(n, o)| format!("{n}{o}")).collect::<String>(), s(f, "cigar"));
    assert!(r0.tags.iter().any(|t| t == &format!("NM:i:{}", n(f, "nm") as i64)), "{:?}", r0.tags);
    assert!(r0.tags.iter().any(|t| t == "RG:Z:grp1"), "{:?}", r0.tags);
    // BAI: the Python index and ours are the same bytes' worth of bins, chunks and linear index.
    let pybai = read_bai(&std::fs::read(d.join("py.bam.bai")).unwrap()).unwrap();
    // A virtual offset at a block's very end and the next block's start name the same place
    // (writers use the first, readers the second); compare in the reader's form.
    let blocks = modeldive_core::bio_bin::bgzf_blocks(&bam).unwrap();
    let norm = |v: u64| match blocks.iter().position(|b| b.0 == v >> 16) {
        Some(k) if (v & 0xffff) as usize == blocks[k].2 && k + 1 < blocks.len() => blocks[k + 1].0 << 16,
        _ => v,
    };
    let canon = |b: &modeldive_core::bio_bin::Bai| {
        let mut b = b.clone();
        for r in b.refs.iter_mut() {
            r.0.iter_mut().for_each(|x| x.1.iter_mut().for_each(|c| *c = (norm(c.0), norm(c.1))));
            r.1.iter_mut().for_each(|v| *v = norm(*v));
        }
        b
    };
    assert_eq!(canon(&build_bai(&bam).unwrap()), canon(&pybai), "BAI built here = BAI written by Python");
    let mut ib = IndexedBam::open(d.join("py.bam").to_str().unwrap()).unwrap();
    assert!(ib.from_file);
    for q in eb.get("queries").and_then(Json::as_array).unwrap() {
        let want: Vec<String> = q.get("names").and_then(Json::as_array).unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
        let (b, e) = (n(q, "beg") as i64, n(q, "end") as i64);
        let (mut got, blocks) = ib.fetch(&s(q, "ref"), b, e, usize::MAX).unwrap();
        let mut names: Vec<String> = got.drain(..).map(|r| r.qname).collect();
        names.sort();
        assert_eq!(names, want, "{q:?} ({blocks} blocks)");
        let (mem, _) = bam_fetch(&bam, &pybai, &s(q, "ref"), b, e).unwrap();
        assert_eq!(mem.len(), want.len());
        assert!(mem.iter().all(|r| (r.pos as i64 - 1) < e && r.pos as i64 - 1 + ref_span(&r.cigar) as i64 > b));
    }
    // bgzip VCF + .tbi (BGZF-compressed index, as tabix writes it).
    let mut tb = Tabix::open(d.join("py.vcf.gz").to_str().unwrap(), TbiConf::vcf()).unwrap();
    assert!(tb.from_file);
    let built = tb.build(TbiConf::vcf()).unwrap();
    let gz = std::fs::read(d.join("py.vcf.gz")).unwrap();
    let blocks = modeldive_core::bio_bin::bgzf_blocks(&gz).unwrap();
    let norm = |v: u64| match blocks.iter().position(|b| b.0 == v >> 16) {
        Some(k) if (v & 0xffff) as usize == blocks[k].2 && k + 1 < blocks.len() => blocks[k + 1].0 << 16,
        _ => v,
    };
    let canon = |b: &modeldive_core::bio_bin::Bai| {
        let mut b = b.clone();
        for r in b.refs.iter_mut() {
            r.0.iter_mut().for_each(|x| x.1.iter_mut().for_each(|c| *c = (norm(c.0), norm(c.1))));
            r.1.iter_mut().for_each(|v| *v = norm(*v));
        }
        b
    };
    assert_eq!(canon(&built.bai), canon(&tb.tbi.bai), "tabix index built here = .tbi written by Python");
    assert_eq!(built.names, tb.tbi.names);
    let ev = ex.get("vcf").unwrap();
    let q = ev.get("query").unwrap();
    let (lines, _) = tb.fetch(&s(q, "ref"), n(q, "beg") as i64, n(q, "end") as i64, 10_000).unwrap();
    let got: Vec<f64> = lines.iter().map(|l| l.split('\t').nth(1).unwrap().parse().unwrap()).collect();
    let want: Vec<f64> = q.get("pos").and_then(Json::as_array).unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    assert_eq!(got, want);
    // BCF 2.2: typed values (int8/16/32, float, strings, GT encoding) from an independent writer.
    let v = read_bcf(&std::fs::read(d.join("py.bcf")).unwrap()).unwrap();
    let eb = ex.get("bcf").and_then(Json::as_array).unwrap();
    assert_eq!(v.vars.len(), eb.len());
    assert_eq!(v.samples, vec!["s1", "s2"]);
    for (x, e) in v.vars.iter().zip(eb) {
        assert_eq!(x.chrom, s(e, "chrom"));
        assert_eq!(x.pos as f64, n(e, "pos"));
        assert_eq!(x.id, s(e, "id"));
        assert_eq!(x.filter, s(e, "filter"));
        assert_eq!(x.qual, Some(n(e, "qual")));
        let info = |k: &str| x.info.iter().find(|i| i.0 == k).map(|i| i.1.clone()).unwrap_or_default();
        assert_eq!(info("DP").parse::<f64>().unwrap(), n(e, "dp"));
        assert!((info("AF").parse::<f64>().unwrap() - n(e, "af")).abs() < 1e-6);
        assert_eq!(x.format, "GT:GQ");
        let gt = e.get("gt").and_then(Json::as_array).unwrap();
        let gq = e.get("gq").and_then(Json::as_array).unwrap();
        for k in 0..2 {
            assert_eq!(x.samples[k], format!("{}:{}", gt[k].as_str().unwrap(), gq[k].as_f64().unwrap()));
        }
    }
}

/// Scale: `MODELDIVE_BIO_BIG=path.bam cargo test --release -p modeldive-core --test bio_interop
/// big_bam -- --ignored --nocapture` (fixture from `.work/bio3/scripts/mk_big.py`).
#[test]
#[ignore]
fn big_bam_streaming_index_and_fetch() {
    let Ok(p) = std::env::var("MODELDIVE_BIO_BIG") else { return };
    let size = std::fs::metadata(&p).unwrap().len();
    let t = std::time::Instant::now();
    let mut ib = IndexedBam::open(&p).unwrap();
    let open_s = t.elapsed().as_secs_f64();
    let r = &ib.header.refs[0];
    let (name, len) = (r.0.clone(), r.1 as i64);
    let mut worst = 0f64;
    let mut total = 0;
    for k in 0..20 {
        let b = len / 20 * k + 12_345;
        let t = std::time::Instant::now();
        let (recs, blocks) = ib.fetch(&name, b, b + 20_000, usize::MAX).unwrap();
        worst = worst.max(t.elapsed().as_secs_f64());
        total += recs.len();
        assert!(!recs.is_empty() && blocks <= 3, "{k}: {} recs, {blocks} blocks", recs.len());
    }
    eprintln!("big BAM {:.2} GB: index built by streaming in {open_s:.1} s; 20 fetches of 20 kb: {total} reads, worst {:.1} ms", size as f64 / 1e9, worst * 1e3);
}
