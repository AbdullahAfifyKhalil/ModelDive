//! The cards of datasets and biology: their arithmetic must give the shown results, and those
//! must be the numbers the views show (computed here a second way).

use modeldive_core::bio;
use modeldive_studio::views::eqflow::{self, bio as cards, stats, Stage};

fn sound(what: &str, s: &[Stage], least: usize) {
    assert!(s.len() >= least, "{what}: {} cards", s.len());
    eqflow::audit(s).unwrap_or_else(|e| panic!("{what}: {e}"));
}

fn result(s: &[Stage], id: &str, i: usize) -> f64 {
    let c = s.iter().find(|s| s.id == id).unwrap_or_else(|| panic!("no card {id}"));
    (c.calc.as_ref().expect("a calculation"))(i, 6).expect("an expression").ex.eval()
}

#[test]
fn columns() {
    let x = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
    let y = [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 8.0, 7.0];
    let n = modeldive_core::datasets::stats::numeric(x.iter().copied());
    for k in 0..x.len() {
        let s = stats::numbers("x", &x, k, k, (n.min, n.max, &n.histogram));
        sound("numbers", &s, 5);
        assert!((result(&s, "mean", 0) - 5.0).abs() < 1e-9);
        assert!((result(&s, "spread", 0) - n.std).abs() < 1e-9);
        assert!((result(&s, "standard", k) - (x[k] - 5.0) / 2.0).abs() < 1e-9);
        let want = (((x[k] - n.min) / (n.max - n.min)) * 24.0).floor().min(23.0);
        assert_eq!(result(&s, "bin", 0), want, "bin of {}", x[k]);
    }
    let t = stats::together("x", "y", &x, &y);
    sound("together", &t, 4);
    let (mx, my) = (5.0, 4.5);
    let c = x.iter().zip(&y).map(|(a, b)| (a - mx) * (b - my)).sum::<f64>() / 8.0;
    let sy = (y.iter().map(|b| (b - my).powi(2)).sum::<f64>() / 8.0).sqrt();
    assert!((result(&t, "correlation", 0) - c / (2.0 * sy)).abs() < 1e-9);
    let l = stats::classes("label", &[("cat".into(), 6), ("dog".into(), 2)], 1);
    sound("classes", &l, 3);
    assert!((result(&l, "entropy", 0) - 0.811278).abs() < 1e-5);
    assert!((result(&l, "weight", 1) - 2.0).abs() < 1e-9);
    // A column with one value has no spread, and must not divide by it.
    sound("constant", &stats::numbers("x", &[3.0; 5], 0, 0, (3.0, 3.0, &[5.0])), 3);
}

#[test]
fn alignments() {
    let (a, b) = ("ATGCGATACGTTAGCTAG", "ATGCGCTACGTAAGCTAGG");
    let score = (1.0, -1.0, -1.0);
    let (ac, bc): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut dp = vec![vec![0.0; bc.len() + 1]; ac.len() + 1];
    for i in 0..=ac.len() {
        for j in 0..=bc.len() {
            dp[i][j] = match (i, j) {
                (0, _) => -(j as f64),
                (_, 0) => -(i as f64),
                _ => (dp[i - 1][j - 1] + if ac[i - 1] == bc[j - 1] { 1.0 } else { -1.0f64 }).max(dp[i - 1][j] - 1.0).max(dp[i][j - 1] - 1.0),
            };
        }
    }
    let al = modeldive_analysis::bio::nw(a, b, 1.0, -1.0, -1.0, None, &mut modeldive_analysis::algo::Tracer::quiet());
    for k in 0..al.path.len() {
        let s = cards::alignment(a, b, &dp, &al.path, (&al.a, &al.b), score, k);
        sound("alignment", &s, 3);
        assert!((result(&s, "score", 0) - al.score).abs() < 1e-9);
    }
}

#[test]
fn biology_files() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../core/tests/bio_data");
    let mut seen = std::collections::BTreeMap::new();
    let list = |d: &std::path::Path| -> Vec<std::path::PathBuf> { std::fs::read_dir(d).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default() };
    let mut files: Vec<_> = list(dir.as_ref()).into_iter().flat_map(|p| if p.is_dir() { list(&p) } else { vec![p] }).collect();
    files.sort();
    for p in files {
        let Ok(raw) = std::fs::read(&p) else { continue };
        let name = p.to_string_lossy().to_string();
        let kind = bio::sniff(&name, &raw).unwrap_or("");
        let s = match kind {
            "fasta" => bio::read_fasta(&raw).map(|v| cards::reads(&bio::qc(&v), 3)),
            "fastq" => bio::read_fastq(&raw).map(|v| cards::reads(&bio::qc(&v), 3)),
            "vcf" => bio::read_vcf(&raw).map(|v| cards::variants(&v.vars)),
            "pdb" => bio::read_pdb(&raw).map(|v| cards::structure(&v, 2)),
            "mmcif" => bio::read_mmcif(&raw).map(|v| cards::structure(&v, 2)),
            "mzml" => modeldive_core::bio_mzml::read_mzml(&raw).map(|v| v.first().map(cards::spectrum).unwrap_or_default()),
            "newick" => bio::read_newick(&String::from_utf8_lossy(&raw)).map(|t| cards::tree(&t)),
            "h5ad" => modeldive_core::bio_h5ad::read_h5ad(&raw).map(|a| cards::cells(&modeldive_studio::views::bio::cells_of(&a).sample)),
            _ => continue,
        };
        let Ok(s) = s else { continue };
        sound(&name, &s, 0);
        *seen.entry(kind).or_insert(0) += s.len();
        println!("{kind:8} {:3} cards {name}", s.len());
    }
    println!("{seen:?}");
}

#[test]
fn small_biology() {
    let t = bio::read_newick("((a:2,b:3):1.5,c:4);").unwrap();
    let s = cards::tree(&t);
    sound("tree", &s, 1);
    assert!((result(&s, "branches", 0) - 4.5).abs() < 1e-9);
    let mut row = vec![-1.0f32; 20];
    row[3] = 0.7;
    let s = cards::mutations("MKTAYIAKQR", &vec![row; 10], &vec![vec![0.3; 10]; 10], 2);
    sound("mutations", &s, 2);
    let s = cards::cells(&cards::CellSample { counts: vec![9.0, 4.0, 1.0], names: ["a", "b", "c"].map(String::from).to_vec(), total: 20.0, gene: Some(("a".into(), 31.0, 7.0)) });
    sound("cells", &s, 3);
    assert!((result(&s, "fold", 0) - 2.0).abs() < 1e-9);
    sound("coverage", &cards::coverage("chr1", 1000, 30000), 1);
    let q = bio::qc(&bio::read_fastq(b"@r\nACGTACGTACGT\n+\nIIIIIIIIIIII\n@s\nACGTACGTACGA\n+\nIIIIIIIIII55\n").unwrap());
    let s = cards::reads(&q, 11);
    sound("reads", &s, 4);
    assert!((result(&s, "phred", 0) - 1e-3).abs() < 1e-9);
}
