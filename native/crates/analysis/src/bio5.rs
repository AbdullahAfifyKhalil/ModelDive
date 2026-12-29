//! The processes of life itself, computed step by step from a real DNA sequence: replication
//! (helicase, leading and lagging strand, Okazaki fragments, ligase), transcription (promoter,
//! polymerase, terminator), splicing (GT…AG introns, cap, poly-A), translation (ribosome, codon
//! by codon, tRNA anticodons, the growing chain), a simplified hydrophobic-polar lattice folding
//! of that chain, mutation (substitution / insertion / deletion, classified by really
//! translating before and after), PCR (denature, anneal, extend), a restriction digest with its
//! gel, and CRISPR-Cas9 (guide with an NGG PAM, cut, repair). Nothing here is a guess: every
//! letter shown is worked out from the sequence given. The folding is a simplified lattice
//! model, not a structure prediction.

use modeldive_core::{obj, Json};

/// The processes, by key (the `life` action's choice and the tab's own list).
pub const PROCESSES: [&str; 10] = ["replication", "transcription", "splicing", "translation", "folding", "mutation", "pcr", "digest", "crispr", "compare"];

/// The English name of each process, in the order of `PROCESSES`.
pub const PROCESS_NAMES: [&str; 10] = [
    "DNA replication",
    "Transcription",
    "Splicing",
    "Protein synthesis",
    "Folding (simplified model)",
    "Mutation",
    "PCR",
    "Restriction digest and gel",
    "CRISPR-Cas9",
    "Compare two sequences",
];

/// What each process is, in one plain sentence.
pub const PROCESS_ABOUT: [&str; 10] = [
    "A cell copies its DNA: helicase opens the two strands and each one is copied into a new partner.",
    "A gene is read into messenger RNA, the working copy the cell translates.",
    "The raw RNA copy is cut: the introns come out, the exons are joined, and the ends are capped.",
    "The ribosome reads the messenger RNA three letters at a time and builds a chain of amino acids.",
    "The finished chain collapses so that its water-fearing parts hide inside, shown here on a simple grid.",
    "One letter of the DNA is changed, added or removed, and both proteins are translated to see what it did.",
    "A piece of DNA is copied again and again in a tube: heat separates, primers stick, the enzyme extends.",
    "Enzymes cut the DNA where they recognise their own short word; the pieces are sorted by length on a gel.",
    "A guide RNA leads Cas9 to one place with an NGG tag next to it, Cas9 cuts, and the cell repairs the break.",
    "Two sequences side by side: the alignment and the algorithms of this view do that work.",
];

/// One step of a process: what happens, in plain words, and the letters it happens to.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Step {
    /// Which part of the process this is (the drawing picks a shape by it).
    pub stage: &'static str,
    /// One or two plain sentences: what is happening now.
    pub note: String,
    /// The place along `a` this step is at.
    pub at: usize,
    /// The main letters of the step (template, mRNA, protein…).
    pub a: String,
    /// The second string (new strand, anticodon, second protein…).
    pub b: String,
    /// Named regions of `a` (from, to exclusive, what it is).
    pub spans: Vec<(usize, usize, &'static str)>,
    /// Real numbers the step produced (copies, energy, lattice coordinates…).
    pub nums: Vec<f64>,
    /// The step's picture, for the processes that draw their own (see `life`).
    pub sketch: Vec<crate::life::Shape>,
    /// A chart of the step for the page.
    pub chart: Option<crate::life::Chart>,
}

impl Step {
    pub fn new(stage: &'static str, note: impl Into<String>) -> Step {
        Step { stage, note: note.into(), ..Default::default() }
    }
    pub fn at(mut self, k: usize) -> Step {
        self.at = k;
        self
    }
    pub fn a(mut self, s: impl Into<String>) -> Step {
        self.a = s.into();
        self
    }
    pub fn b(mut self, s: impl Into<String>) -> Step {
        self.b = s.into();
        self
    }
    pub fn span(mut self, from: usize, to: usize, what: &'static str) -> Step {
        self.spans.push((from, to, what));
        self
    }
    pub fn nums(mut self, v: Vec<f64>) -> Step {
        self.nums = v;
        self
    }
    pub fn sketch(mut self, v: Vec<crate::life::Shape>) -> Step {
        self.sketch = v;
        self
    }
    pub fn chart(mut self, c: crate::life::Chart) -> Step {
        self.chart = Some(c);
        self
    }
}

/// A whole process run: its steps and its results.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Run {
    pub process: String,
    pub dna: String,
    pub steps: Vec<Step>,
    /// Results for `View::data` (protein before and after, fragment lengths, copies…).
    pub out: Json,
}

// ---------------------------------------------------------------- letters

/// The partner of one DNA base (anything unknown stays N).
pub fn complement(c: char) -> char {
    match c.to_ascii_uppercase() {
        'A' => 'T',
        'T' | 'U' => 'A',
        'C' => 'G',
        'G' => 'C',
        _ => 'N',
    }
}

/// The partner strand, written in the same direction as the one given (3'→5').
pub fn complement_str(s: &str) -> String {
    s.chars().map(complement).collect()
}

/// The partner strand read the way a cell reads it, 5'→3'.
pub fn revcomp(s: &str) -> String {
    s.chars().rev().map(complement).collect()
}

/// DNA to RNA: T becomes U.
pub fn to_rna(s: &str) -> String {
    s.chars().map(|c| match c.to_ascii_uppercase() {
        'T' => 'U',
        u => u,
    })
    .collect()
}

/// RNA to DNA: U becomes T.
pub fn to_dna(s: &str) -> String {
    s.chars().map(|c| match c.to_ascii_uppercase() {
        'U' => 'T',
        u => u,
    })
    .collect()
}

/// Only A, C, G, T (and U read as T), in capitals; everything else is dropped.
pub fn clean_dna(s: &str) -> String {
    s.chars()
        .map(|c| c.to_ascii_uppercase())
        .filter(|c| matches!(c, 'A' | 'C' | 'G' | 'T' | 'U'))
        .map(|c| if c == 'U' { 'T' } else { c })
        .collect()
}

fn base_index(c: char) -> Option<usize> {
    match c.to_ascii_uppercase() {
        'T' | 'U' => Some(0),
        'C' => Some(1),
        'A' => Some(2),
        'G' => Some(3),
        _ => None,
    }
}

/// The standard genetic code, in the TCAG order of the textbook table ('*' = stop).
const CODON_TABLE: &[u8; 64] = b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";

/// The amino acid one codon stands for ('*' = stop, 'X' = the codon has an unknown letter).
pub fn codon_aa(codon: &str) -> char {
    let mut it = codon.chars();
    match (it.next().and_then(base_index), it.next().and_then(base_index), it.next().and_then(base_index)) {
        (Some(a), Some(b), Some(c)) => CODON_TABLE[a * 16 + b * 4 + c] as char,
        _ => 'X',
    }
}

/// The tRNA anticodon that pairs with an mRNA codon (read 3'→5' against it, so written here in
/// the order the bases face the codon).
pub fn anticodon(codon: &str) -> String {
    codon.chars().map(|c| if complement(c) == 'T' { 'U' } else { complement(c) }).collect()
}

/// The three-letter name of an amino acid letter.
pub fn amino_name(aa: char) -> &'static str {
    match aa.to_ascii_uppercase() {
        'A' => "Ala",
        'R' => "Arg",
        'N' => "Asn",
        'D' => "Asp",
        'C' => "Cys",
        'Q' => "Gln",
        'E' => "Glu",
        'G' => "Gly",
        'H' => "His",
        'I' => "Ile",
        'L' => "Leu",
        'K' => "Lys",
        'M' => "Met",
        'F' => "Phe",
        'P' => "Pro",
        'S' => "Ser",
        'T' => "Thr",
        'W' => "Trp",
        'Y' => "Tyr",
        'V' => "Val",
        '*' => "stop",
        _ => "unknown",
    }
}

/// Water-fearing amino acids (the H of the hydrophobic-polar model).
pub fn hydrophobic(aa: char) -> bool {
    matches!(aa.to_ascii_uppercase(), 'A' | 'V' | 'L' | 'I' | 'M' | 'F' | 'W' | 'C')
}

/// Translate RNA (or DNA) from `from`, codon by codon, stopping at the first stop codon. Returns
/// the protein and whether a stop codon ended it.
pub fn translate_from(seq: &str, from: usize) -> (String, bool) {
    let s: Vec<char> = to_rna(seq).chars().collect();
    let mut out = String::new();
    let mut k = from;
    while k + 3 <= s.len() {
        let c: String = s[k..k + 3].iter().collect();
        let aa = codon_aa(&c);
        if aa == '*' {
            return (out, true);
        }
        out.push(aa);
        k += 3;
    }
    (out, false)
}

/// Where the first start codon (ATG / AUG) is, from `from`.
pub fn find_start(seq: &str, from: usize) -> Option<usize> {
    let s = to_rna(seq);
    let b = s.as_bytes();
    (from..b.len().saturating_sub(2)).find(|&k| &b[k..k + 3] == b"AUG")
}

/// Translate the open reading frame that begins at the first start codon (or frame 0 when there
/// is none): (start index, protein, ended at a stop codon).
pub fn translate_orf(seq: &str) -> (usize, String, bool) {
    let start = find_start(seq, 0).unwrap_or(0);
    let (p, stopped) = translate_from(seq, start);
    (start, p, stopped)
}

/// The protein of each of the three reading frames of one strand.
pub fn reading_frames(seq: &str) -> [String; 3] {
    [0, 1, 2].map(|f| {
        let s = to_rna(seq);
        let b: Vec<char> = s.chars().collect();
        let mut out = String::new();
        let mut k = f;
        while k + 3 <= b.len() {
            out.push(codon_aa(&b[k..k + 3].iter().collect::<String>()));
            k += 3;
        }
        out
    })
}

// ---------------------------------------------------------------- 1. replication

/// How many bases one Okazaki fragment is in this picture (a real one is 1 000–2 000).
pub const OKAZAKI: usize = 12;

/// DNA replication: helicase opens the duplex, the leading strand is copied in one run, the
/// lagging strand in Okazaki fragments that ligase then joins.
pub fn replication(dna: &str) -> Run {
    let dna = clean_dna(dna);
    let n = dna.len();
    let mut steps = Vec::new();
    let partner = complement_str(&dna);
    steps.push(
        Step::new("open", format!("Helicase lands on the double helix and begins to unwind it. The two strands are partners: every A faces a T, every G faces a C, over all {n} base pairs."))
            .a(dna.clone())
            .b(partner.clone()),
    );
    // Opening: the fork walks along the duplex.
    let opens = 3usize;
    for k in 1..=opens {
        let upto = n * k / opens;
        steps.push(
            Step::new("fork", format!("The replication fork has opened {upto} of {n} base pairs. Each single strand is now a template that can be copied."))
                .at(upto)
                .a(dna.clone())
                .b(partner.clone())
                .span(0, upto, "open"),
        );
    }
    // Leading strand: one continuous run 5'→3'.
    let leading = complement_str(&dna);
    let runs = 3usize;
    for k in 1..=runs {
        let upto = n * k / runs;
        steps.push(
            Step::new("leading", format!("DNA polymerase follows the fork on the leading strand and writes {upto} new bases in one unbroken run, each one the partner of the base it reads."))
                .at(upto)
                .a(dna.clone())
                .b(leading[..upto].to_string())
                .span(0, upto, "leading"),
        );
    }
    // Lagging strand: fragments, written backwards away from the fork.
    let frags: Vec<(usize, usize)> = (0..n).step_by(OKAZAKI).map(|s| (s, (s + OKAZAKI).min(n))).collect();
    let mut made = vec![' '; n];
    for (i, &(s, e)) in frags.iter().enumerate() {
        for k in s..e {
            made[k] = complement(dna.as_bytes()[k] as char);
        }
        steps.push(
            Step::new("okazaki", format!("The other template runs the wrong way, so it is copied in pieces. Okazaki fragment {} covers bases {}–{} ({} bases).", i + 1, s + 1, e, e - s))
                .at(s)
                .a(dna.clone())
                .b(made.iter().collect::<String>())
                .span(s, e, "okazaki"),
        );
    }
    let joined: String = made.iter().collect();
    steps.push(
        Step::new("ligase", format!("Ligase seals the nicks between the {} fragments into one strand. Both new strands now match their templates exactly.", frags.len()))
            .a(dna.clone())
            .b(joined.clone()),
    );
    steps.push(
        Step::new("done", "Two double helices stand where one stood. Each keeps one old strand and one new one, which is why this is called semi-conservative copying.")
            .a(dna.clone())
            .b(partner.clone()),
    );
    let out = obj! {
        "template" => dna.as_str(),
        "new_leading" => leading.as_str(),
        "new_lagging" => joined.as_str(),
        "okazaki_fragments" => frags.len(),
        "fragment_length" => OKAZAKI,
        "base_pairs" => n,
        "faithful" => joined == partner,
    };
    Run { process: "replication".into(), dna, steps, out }
}

// ---------------------------------------------------------------- 2. transcription

/// Where a TATA box sits, if the sequence has one (the first TATA, with its position).
pub fn find_tata(dna: &str) -> Option<usize> {
    let b = dna.as_bytes();
    (0..b.len().saturating_sub(3)).find(|&k| &b[k..k + 4] == b"TATA")
}

/// Transcription: the promoter is found, RNA polymerase writes messenger RNA from the template
/// strand, and stops at a terminator.
pub fn transcription(dna: &str) -> Run {
    let dna = clean_dna(dna);
    let n = dna.len();
    let mut steps = Vec::new();
    let tata = find_tata(&dna);
    let start = match tata {
        Some(t) => (t + 4 + 6).min(n),
        None => 0,
    };
    match tata {
        Some(t) => steps.push(
            Step::new("promoter", format!("The polymerase finds the promoter: a TATA box at base {}. It does not copy the promoter; it starts a little after it, at base {}.", t + 1, start + 1))
                .at(t)
                .a(dna.clone())
                .span(t, t + 4, "tata")
                .span(start, n, "gene"),
        ),
        None => steps.push(
            Step::new("promoter", "This sequence carries no TATA box, so the copy is taken from the first base onwards.")
                .a(dna.clone())
                .span(0, n, "gene"),
        ),
    }
    steps.push(
        Step::new("unwind", "The two strands come apart over a short bubble. The lower strand is the template: the RNA is built as its partner, which makes the RNA read the same as the upper strand, with U in place of T.")
            .at(start)
            .a(dna.clone())
            .span(start, (start + 8).min(n), "open"),
    );
    // The RNA: the coding strand with U, from `start` to the end (or a terminator).
    let coding = &dna[start..];
    let rna_full = to_rna(coding);
    let runs = 6usize.min(rna_full.len().max(1));
    for k in 1..=runs {
        let upto = rna_full.len() * k / runs;
        steps.push(
            Step::new("write", format!("The polymerase has written {upto} RNA bases. The last ones are {}.", &rna_full[upto.saturating_sub(6)..upto]))
                .at(start + upto)
                .a(dna.clone())
                .b(rna_full[..upto].to_string())
                .span(start, start + upto, "written"),
        );
    }
    steps.push(
        Step::new("release", format!("The polymerase reaches the end of the gene and lets go. The messenger RNA, {} bases long, floats free.", rna_full.len()))
            .at(n)
            .a(dna.clone())
            .b(rna_full.clone()),
    );
    let out = obj! {
        "promoter_tata" => tata.map(|t| Json::from(t + 1)).unwrap_or(Json::Null),
        "start" => start + 1,
        "mrna" => rna_full.as_str(),
        "mrna_length" => rna_full.len(),
        "template_strand" => complement_str(coding),
    };
    Run { process: "transcription".into(), dna, steps, out }
}

// ---------------------------------------------------------------- 3. splicing

/// The smallest piece this code will treat as an intron.
pub const MIN_INTRON: usize = 8;

/// Introns of a pre-mRNA, by the GT…AG rule (written here on the DNA letters): (start, end
/// exclusive). Introns never overlap and each is at least `MIN_INTRON` long.
pub fn find_introns(dna: &str) -> Vec<(usize, usize)> {
    let b = dna.as_bytes();
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut k = 0usize;
    while k + MIN_INTRON <= b.len() {
        if &b[k..k + 2] == b"GT" {
            // The nearest AG that leaves a long enough intron.
            if let Some(end) = (k + MIN_INTRON - 2..b.len().saturating_sub(1)).find(|&e| &b[e..e + 2] == b"AG") {
                out.push((k, end + 2));
                k = end + 2;
                continue;
            }
        }
        k += 1;
    }
    out
}

/// Splicing: the introns (GT…AG) are cut out, the exons joined, a cap put on the front and a
/// poly-A tail on the back.
pub fn splicing(dna: &str) -> Run {
    let dna = clean_dna(dna);
    let pre = to_rna(&dna);
    let introns = find_introns(&dna);
    let mut exons: Vec<(usize, usize)> = Vec::new();
    let mut at = 0usize;
    for &(s, e) in &introns {
        if s > at {
            exons.push((at, s));
        }
        at = e;
    }
    if at < dna.len() {
        exons.push((at, dna.len()));
    }
    let mut steps = Vec::new();
    let mut spans: Vec<(usize, usize, &'static str)> = introns.iter().map(|&(s, e)| (s, e, "intron")).collect();
    spans.extend(exons.iter().map(|&(s, e)| (s, e, "exon")));
    let mut first = Step::new(
        "pre",
        format!("The raw copy of the gene is {} bases long. {} piece(s) of it are introns: each begins with GU and ends with AG, which is how the splicing machine recognises them.", pre.len(), introns.len()),
    )
    .a(pre.clone());
    first.spans = spans.clone();
    steps.push(first);
    let mut mature = pre.clone();
    let mut removed = 0usize;
    for (i, &(s, e)) in introns.iter().enumerate() {
        let mut st = Step::new(
            "cut",
            format!("The spliceosome grips intron {} (bases {}–{}, {} long), bends it into a lariat and cuts it out.", i + 1, s + 1, e, e - s),
        )
        .at(s)
        .a(pre.clone())
        .span(s, e, "cutting");
        st.spans.extend(spans.iter().copied());
        steps.push(st);
        let (a, b) = (s - removed, e - removed);
        mature.replace_range(a..b, "");
        removed += e - s;
        steps.push(
            Step::new("join", format!("The two exons on either side are joined. The working copy is now {} bases long.", mature.len()))
                .at(a)
                .a(mature.clone()),
        );
    }
    let capped = format!("m7G{mature}");
    steps.push(
        Step::new("cap", "A cap (a modified G) is stuck on the front. It tells the ribosome where to start and keeps the copy from being eaten.")
            .a(capped.clone()),
    );
    let tail = "A".repeat(20);
    let finished = format!("{capped}{tail}");
    steps.push(
        Step::new("tail", format!("A tail of {} A's is added to the back. The longer the tail, the longer the copy survives in the cell.", tail.len()))
            .a(finished.clone())
            .b(mature.clone()),
    );
    let out = obj! {
        "pre_mrna" => pre.as_str(),
        "introns" => Json::Array(introns.iter().map(|&(s, e)| Json::Array(vec![(s + 1).into(), e.into()])).collect()),
        "exons" => Json::Array(exons.iter().map(|&(s, e)| Json::Array(vec![(s + 1).into(), e.into()])).collect()),
        "mature_mrna" => mature.as_str(),
        "mature_length" => mature.len(),
        "with_cap_and_tail" => finished.as_str(),
    };
    Run { process: "splicing".into(), dna, steps, out }
}

// ---------------------------------------------------------------- 4. translation

/// Translation: the ribosome finds the start codon and reads the messenger RNA three letters at
/// a time, each codon brought in by a tRNA whose anticodon pairs with it.
pub fn translation(dna: &str) -> Run {
    let dna = clean_dna(dna);
    let rna = to_rna(&dna);
    let start = find_start(&rna, 0).unwrap_or(0);
    let mut steps = Vec::new();
    steps.push(
        Step::new("scan", match find_start(&rna, 0) {
            Some(s) => format!("The small part of the ribosome slides along the messenger RNA until it meets AUG at base {}. That is where the protein begins, and AUG always means methionine.", s + 1),
            None => "This copy has no AUG, so the reading is shown from its first base.".to_string(),
        })
        .at(start)
        .a(rna.clone())
        .span(start, (start + 3).min(rna.len()), "start"),
    );
    let mut protein = String::new();
    let mut k = start;
    let mut stopped = false;
    while k + 3 <= rna.len() {
        let codon = rna[k..k + 3].to_string();
        let aa = codon_aa(&codon);
        if aa == '*' {
            stopped = true;
            steps.push(
                Step::new("stop", format!("Codon {codon} means stop. No tRNA fits it; a release factor comes instead and the finished chain of {} amino acids is let go.", protein.chars().count()))
                    .at(k)
                    .a(rna.clone())
                    .b(protein.clone())
                    .span(k, k + 3, "stop"),
            );
            break;
        }
        protein.push(aa);
        let anti = anticodon(&codon);
        steps.push(
            Step::new("codon", format!("Codon {} of the chain is {codon}. A tRNA carrying {} arrives with the anticodon {anti}, which pairs base for base, and its amino acid is tied to the chain.", protein.chars().count(), amino_name(aa)))
                .at(k)
                .a(rna.clone())
                .b(protein.clone())
                .span(k, k + 3, "codon")
                .nums(vec![aa as u32 as f64]),
        );
        k += 3;
    }
    if !stopped {
        steps.push(
            Step::new("end", format!("The copy runs out before a stop codon. The chain is {} amino acids long so far.", protein.chars().count()))
                .at(rna.len())
                .a(rna.clone())
                .b(protein.clone()),
        );
    }
    let out = obj! {
        "mrna" => rna.as_str(),
        "start" => start + 1,
        "protein" => protein.as_str(),
        "length" => protein.chars().count(),
        "stopped_at_stop_codon" => stopped,
        "reading_frames" => Json::Array(reading_frames(&rna).iter().map(|f| Json::from(f.as_str())).collect()),
    };
    Run { process: "translation".into(), dna, steps, out }
}

// ---------------------------------------------------------------- 5. folding (simplified)

/// A folding of a chain on a square grid: where each amino acid sits and how good it is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fold {
    /// Grid place of every amino acid, in chain order.
    pub points: Vec<(i32, i32)>,
    /// Energy: minus one for every pair of water-fearing neighbours that are not chain neighbours.
    pub energy: i32,
    /// Those touching pairs.
    pub contacts: Vec<(usize, usize)>,
}

fn fold_energy(points: &[(i32, i32)], h: &[bool]) -> (i32, Vec<(usize, usize)>) {
    let mut e = 0;
    let mut c = Vec::new();
    for i in 0..points.len() {
        for j in i + 2..points.len() {
            if h[i] && h[j] {
                let d = (points[i].0 - points[j].0).abs() + (points[i].1 - points[j].1).abs();
                if d == 1 {
                    e -= 1;
                    c.push((i, j));
                }
            }
        }
    }
    (e, c)
}

/// A straight chain, as the search starts.
fn straight(n: usize) -> Vec<(i32, i32)> {
    (0..n as i32).map(|k| (k, 0)).collect()
}

/// Turn the chain about one point (the pivot move of lattice folding).
fn pivot(points: &[(i32, i32)], at: usize, turn: u8) -> Vec<(i32, i32)> {
    let o = points[at];
    points
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            if k <= at {
                p
            } else {
                let (dx, dy) = (p.0 - o.0, p.1 - o.1);
                let (nx, ny) = match turn {
                    0 => (-dy, dx),
                    1 => (dy, -dx),
                    _ => (-dx, -dy),
                };
                (o.0 + nx, o.1 + ny)
            }
        })
        .collect()
}

fn self_avoiding(points: &[(i32, i32)]) -> bool {
    let mut seen = std::collections::HashSet::with_capacity(points.len());
    points.iter().all(|p| seen.insert(*p))
}

/// Fold a chain on a square grid, hiding its water-fearing parts inside: the best of a fixed,
/// repeatable search (pivot moves, always accepting a better or equal fold). A simplified model
/// of collapse, not a prediction of the real structure. The steps show the collapse happening.
pub fn fold_chain(protein: &str, rounds: usize) -> (Fold, Vec<Fold>) {
    let seq: Vec<char> = protein.chars().take(60).collect();
    let h: Vec<bool> = seq.iter().map(|c| hydrophobic(*c)).collect();
    let n = seq.len();
    if n < 3 {
        let p = straight(n);
        let (e, c) = fold_energy(&p, &h);
        return (Fold { points: p, energy: e, contacts: c }, Vec::new());
    }
    let mut cur = straight(n);
    let (mut cur_e, _) = fold_energy(&cur, &h);
    let mut best = cur.clone();
    let mut best_e = cur_e;
    let mut track = Vec::new();
    // A fixed pseudo-random walk (a small linear congruential generator), so the same chain
    // always folds the same way.
    let mut rng: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) as usize
    };
    let keep_every = (rounds / 8).max(1);
    for it in 0..rounds {
        let at = 1 + next() % (n - 1);
        let turn = (next() % 3) as u8;
        let cand = pivot(&cur, at, turn);
        if self_avoiding(&cand) {
            let (e, _) = fold_energy(&cand, &h);
            if e <= cur_e {
                cur = cand;
                cur_e = e;
                if e < best_e {
                    best_e = e;
                    best = cur.clone();
                }
            }
        }
        if it % keep_every == 0 {
            let (e, c) = fold_energy(&cur, &h);
            track.push(Fold { points: cur.clone(), energy: e, contacts: c });
        }
    }
    let (e, c) = fold_energy(&best, &h);
    let fold = Fold { points: best, energy: e, contacts: c };
    track.push(fold.clone());
    (fold, track)
}

/// The folding process: the protein of the sequence collapses on a grid, step by step.
pub fn folding(dna: &str) -> Run {
    let dna = clean_dna(dna);
    let (_, protein, _) = translate_orf(&dna);
    let (best, track) = fold_chain(&protein, 4000);
    let hcount = protein.chars().filter(|c| hydrophobic(*c)).count();
    let mut steps = Vec::new();
    steps.push(
        Step::new("chain", format!(
            "The chain this sequence makes is {} amino acids long; {hcount} of them fear water. Stretched out it has no contacts at all. This grid model is a simplified picture of folding, not a prediction of the real shape.",
            protein.chars().count()
        ))
        .a(protein.clone())
        .nums(flat(&straight(protein.chars().count()))),
    );
    for (i, f) in track.iter().enumerate() {
        let last = i + 1 == track.len();
        steps.push(
            Step::new(if last { "folded" } else { "collapse" }, if last {
                format!("The best fold found: {} pairs of water-fearing parts have come to touch, so the energy of this model is {}. They sit together in the middle, with the water-loving ones on the outside.", f.contacts.len(), f.energy)
            } else {
                format!("The chain turns about one of its joints. {} water-fearing pairs are touching now (energy {}).", f.contacts.len(), f.energy)
            })
            .a(protein.clone())
            .nums(flat(&f.points)),
        );
    }
    let out = obj! {
        "protein" => protein.as_str(),
        "length" => protein.chars().count(),
        "hydrophobic" => hcount,
        "energy" => best.energy as f64,
        "contacts" => best.contacts.len(),
        "model" => "hydrophobic-polar square lattice (simplified; not a structure prediction)",
    };
    Run { process: "folding".into(), dna, steps, out }
}

fn flat(p: &[(i32, i32)]) -> Vec<f64> {
    p.iter().flat_map(|&(x, y)| [x as f64, y as f64]).collect()
}

// ---------------------------------------------------------------- 6. mutation

/// The kinds of mutation this code can make.
pub const MUTATIONS: [&str; 3] = ["substitution", "insertion", "deletion"];

/// What one change did to the protein.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MutClass {
    /// The protein is unchanged.
    Silent,
    /// One amino acid became another.
    Missense,
    /// A stop codon appeared early and cut the protein short.
    Nonsense,
    /// Letters were added or lost, so everything after is read in a different frame.
    Frameshift,
    /// The start codon itself was lost.
    StartLost,
}

impl MutClass {
    pub fn key(&self) -> &'static str {
        match self {
            MutClass::Silent => "silent",
            MutClass::Missense => "missense",
            MutClass::Nonsense => "nonsense",
            MutClass::Frameshift => "frameshift",
            MutClass::StartLost => "start_lost",
        }
    }
    /// What it means, in plain words.
    pub fn about(&self) -> &'static str {
        match self {
            MutClass::Silent => "Silent: the letter changed but the protein did not. Several codons mean the same amino acid.",
            MutClass::Missense => "Missense: one amino acid of the protein became a different one.",
            MutClass::Nonsense => "Nonsense: a stop codon appeared early, so the protein is cut short.",
            MutClass::Frameshift => "Frameshift: letters were added or lost, so every codon after this point is read differently.",
            MutClass::StartLost => "The start codon itself was lost, so this reading no longer begins where it did.",
        }
    }
}

/// The result of one mutation, with both proteins really translated.
#[derive(Clone, Debug, PartialEq)]
pub struct Mutation {
    pub kind: &'static str,
    pub position: usize,
    pub before_dna: String,
    pub after_dna: String,
    pub before_protein: String,
    pub after_protein: String,
    pub class: MutClass,
    /// The first amino acid that differs (1-based), with the letters before and after.
    pub changed_at: Option<(usize, char, char)>,
}

/// Change, add or remove one base and translate both ways. `position` is 1-based along the DNA.
pub fn mutate(dna: &str, kind: &str, position: usize, base: Option<char>) -> Result<Mutation, String> {
    let dna = clean_dna(dna);
    let n = dna.len();
    if position == 0 || position > n {
        return Err(format!("position must lie in 1–{n}"));
    }
    let i = position - 1;
    let old = dna.as_bytes()[i] as char;
    let kind: &'static str = MUTATIONS.iter().find(|k| **k == kind).copied().ok_or_else(|| format!("mutation must be one of {}", MUTATIONS.join(", ")))?;
    let newbase = match base.map(|b| b.to_ascii_uppercase()) {
        Some(b) if matches!(b, 'A' | 'C' | 'G' | 'T') => b,
        Some(b) => return Err(format!("{b} is not a DNA base (A, C, G or T)")),
        // No base given: a substitution turns a purine into the other purine and a pyrimidine
        // into the other pyrimidine (a transition, the commonest kind); an insertion adds an A.
        None => match old {
            'A' => 'G',
            'G' => 'A',
            'C' => 'T',
            'T' => 'C',
            _ => 'A',
        },
    };
    let mut after = dna.clone();
    match kind {
        "substitution" => {
            after.replace_range(i..i + 1, &newbase.to_string());
        }
        "insertion" => {
            after.insert(i, newbase);
        }
        _ => {
            after.remove(i);
        }
    }
    let (s0, p0, _) = translate_orf(&dna);
    let (s1, p1, _) = translate_orf(&after);
    let frame_broken = kind != "substitution";
    let class = if p0 == p1 && !frame_broken {
        MutClass::Silent
    } else if frame_broken {
        MutClass::Frameshift
    } else if find_start(&dna, 0).is_some() && find_start(&after, 0).map(|s| s != s0).unwrap_or(true) {
        MutClass::StartLost
    } else if p1.chars().count() < p0.chars().count() {
        MutClass::Nonsense
    } else if p0 == p1 {
        MutClass::Silent
    } else {
        MutClass::Missense
    };
    let changed_at = p0
        .chars()
        .zip(p1.chars())
        .position(|(a, b)| a != b)
        .map(|k| (k + 1, p0.chars().nth(k).unwrap_or('?'), p1.chars().nth(k).unwrap_or('?')))
        .or_else(|| {
            (p0 != p1).then(|| {
                let k = p0.chars().count().min(p1.chars().count());
                (k + 1, p0.chars().nth(k).unwrap_or('-'), p1.chars().nth(k).unwrap_or('-'))
            })
        });
    let _ = s1;
    Ok(Mutation { kind, position, before_dna: dna, after_dna: after, before_protein: p0, after_protein: p1, class, changed_at })
}

/// The mutation process, as steps: the place, the change, both translations, the verdict.
pub fn mutation(dna: &str, kind: &str, position: usize, base: Option<char>) -> Run {
    let dna_clean = clean_dna(dna);
    let m = match mutate(&dna_clean, kind, position, base) {
        Ok(m) => m,
        Err(e) => {
            return Run {
                process: "mutation".into(),
                dna: dna_clean,
                steps: vec![Step::new("error", e.clone())],
                out: obj! { "error" => e.as_str() },
            }
        }
    };
    let i = m.position - 1;
    let codon_no = i / 3 + 1;
    let mut steps = vec![
        Step::new("before", format!("Before the change: this reading makes a protein of {} amino acids.", m.before_protein.chars().count()))
            .at(i)
            .a(m.before_dna.clone())
            .b(m.before_protein.clone())
            .span(i - i % 3, i - i % 3 + 3, "codon"),
        Step::new(
            "change",
            match m.kind {
                "substitution" => format!("Base {} of the DNA ({}) is changed to {}. It sits in codon {codon_no}.", m.position, m.before_dna.as_bytes()[i] as char, m.after_dna.as_bytes()[i] as char),
                "insertion" => format!("A base is pushed in at position {}. The DNA is now one letter longer, so the codons after it all shift.", m.position),
                _ => format!("Base {} ({}) is taken out. The DNA is one letter shorter, so the codons after it all shift.", m.position, m.before_dna.as_bytes()[i] as char),
            },
        )
        .at(i)
        .a(m.after_dna.clone())
        .b(m.after_protein.clone())
        .span(i, (i + 1).min(m.after_dna.len()), "changed"),
        Step::new("after", format!("After the change the protein is {} amino acids long.", m.after_protein.chars().count()))
            .at(i)
            .a(m.after_dna.clone())
            .b(m.after_protein.clone()),
    ];
    let verdict = match m.changed_at {
        Some((k, a, b)) => format!("{} Amino acid {k} went from {a} ({}) to {b} ({}).", m.class.about(), amino_name(a), amino_name(b)),
        None => m.class.about().to_string(),
    };
    steps.push(
        Step::new("verdict", verdict)
            .at(i)
            .a(m.before_protein.clone())
            .b(m.after_protein.clone()),
    );
    let out = obj! {
        "kind" => m.kind,
        "position" => m.position,
        "class" => m.class.key(),
        "dna_before" => m.before_dna.as_str(),
        "dna_after" => m.after_dna.as_str(),
        "protein_before" => m.before_protein.as_str(),
        "protein_after" => m.after_protein.as_str(),
        "changed_amino_acid" => m.changed_at.map(|(k, a, b)| obj! { "at" => k, "from" => a.to_string(), "to" => b.to_string() }).unwrap_or(Json::Null),
        "explanation" => m.class.about(),
    };
    Run { process: "mutation".into(), dna: m.before_dna.clone(), steps, out }
}

// ---------------------------------------------------------------- 7. PCR

/// How long the primers of the shown reaction are.
pub const PRIMER: usize = 10;

/// PCR: the three steps of a cycle, and how many copies each one leaves.
pub fn pcr(dna: &str, cycles: usize) -> Run {
    let dna = clean_dna(dna);
    let cycles = cycles.clamp(1, 12);
    let n = dna.len();
    let plen = PRIMER.min(n);
    let fwd = dna[..plen].to_string();
    let rev = revcomp(&dna[n.saturating_sub(plen)..]);
    let mut steps = vec![Step::new(
        "primers",
        format!("The two primers are short pieces that mark the ends of what is to be copied: {fwd} on one strand and {rev} on the other. Everything between them, {n} bases, is the piece that will be multiplied."),
    )
    .a(dna.clone())
    .b(format!("{fwd} / {rev}"))
    .span(0, plen, "primer_f")
    .span(n - plen, n, "primer_r")];
    let mut copies: f64 = 1.0;
    for c in 1..=cycles {
        steps.push(
            Step::new("denature", format!("Cycle {c}, 95 °C: the heat breaks the hydrogen bonds and the two strands come apart. {copies:.0} double strands become {:.0} single ones.", copies * 2.0))
                .at(c)
                .a(dna.clone())
                .nums(vec![copies]),
        );
        steps.push(
            Step::new("anneal", format!("Cycle {c}, 55 °C: cooled down, the primers find their matching ends and stick there, one on each strand."))
                .at(c)
                .a(dna.clone())
                .span(0, plen, "primer_f")
                .span(n - plen, n, "primer_r")
                .nums(vec![copies]),
        );
        copies *= 2.0;
        steps.push(
            Step::new("extend", format!("Cycle {c}, 72 °C: the heat-proof polymerase extends each primer into a whole new partner strand. There are now {copies:.0} copies, from the one we started with."))
                .at(c)
                .a(dna.clone())
                .b(complement_str(&dna))
                .nums(vec![copies]),
        );
    }
    // Copies of exactly the wanted length: the classic 2^n − 2n.
    let exact = (2f64.powi(cycles as i32) - 2.0 * cycles as f64).max(0.0);
    steps.push(
        Step::new("done", format!("After {cycles} cycles there are {copies:.0} copies in the tube. {exact:.0} of them are exactly the wanted piece; the rest are longer pieces made in the first cycles."))
            .a(dna.clone())
            .nums(vec![copies, exact]),
    );
    let out = obj! {
        "amplicon" => dna.as_str(),
        "amplicon_length" => n,
        "forward_primer" => fwd.as_str(),
        "reverse_primer" => rev.as_str(),
        "cycles" => cycles,
        "copies" => copies,
        "exact_length_copies" => exact,
    };
    Run { process: "pcr".into(), dna, steps, out }
}

// ---------------------------------------------------------------- 8. digest and gel

/// The restriction enzymes: name, the word it recognises, and how far into that word it cuts.
pub const ENZYMES: [(&str, &str, usize); 3] = [("EcoRI", "GAATTC", 1), ("BamHI", "GGATCC", 1), ("HindIII", "AAGCTT", 1)];

/// Where each enzyme cuts: (enzyme, site start 0-based, cut position 0-based).
pub fn sites(dna: &str) -> Vec<(&'static str, usize, usize)> {
    let b = dna.as_bytes();
    let mut out = Vec::new();
    for (name, word, off) in ENZYMES {
        let w = word.as_bytes();
        if b.len() >= w.len() {
            for k in 0..=b.len() - w.len() {
                if &b[k..k + w.len()] == w {
                    out.push((name, k, k + off));
                }
            }
        }
    }
    out.sort_by_key(|x| x.1);
    out
}

/// A restriction digest and the gel it is run on.
pub fn digest(dna: &str) -> Run {
    let dna = clean_dna(dna);
    let n = dna.len();
    let found = sites(&dna);
    let mut steps = vec![Step::new(
        "scan",
        if found.is_empty() {
            format!("None of the three enzymes finds its word in these {n} bases, so the DNA stays whole. EcoRI looks for GAATTC, BamHI for GGATCC and HindIII for AAGCTT.")
        } else {
            format!("The three enzymes read along the DNA for their own word. {} site(s) are found: {}.", found.len(), found.iter().map(|(e, s, _)| format!("{e} at {}", s + 1)).collect::<Vec<_>>().join(", "))
        },
    )
    .a(dna.clone())];
    for (name, s, _) in &found {
        let word = ENZYMES.iter().find(|e| e.0 == *name).map(|e| e.1).unwrap_or("");
        steps.last_mut().unwrap().spans.push((*s, s + word.len(), "site"));
    }
    let mut cuts: Vec<usize> = found.iter().map(|x| x.2).collect();
    cuts.sort_unstable();
    cuts.dedup();
    for (i, &c) in cuts.iter().enumerate() {
        let (name, s, _) = found.iter().find(|x| x.2 == c).copied().unwrap_or(("", c, c));
        steps.push(
            Step::new("cut", format!("Cut {}: {name} cuts the backbone at base {c}, inside its site at {}. The cut is staggered, which leaves short sticky ends.", i + 1, s + 1))
                .at(c)
                .a(dna.clone())
                .span(s, s + 6, "site"),
        );
    }
    // The pieces, in the order they lie along the DNA.
    let mut edges = vec![0usize];
    edges.extend(cuts.iter().copied());
    edges.push(n);
    let frags: Vec<(usize, usize)> = edges.windows(2).map(|w| (w[0], w[1])).filter(|(a, b)| b > a).collect();
    let mut lengths: Vec<usize> = frags.iter().map(|&(a, b)| b - a).collect();
    steps.push(
        Step::new("pieces", format!("The DNA falls into {} piece(s): {} bases long.", frags.len(), lengths.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(", ")))
            .a(dna.clone())
            .nums(lengths.iter().map(|&l| l as f64).collect()),
    );
    lengths.sort_unstable_by(|a, b| b.cmp(a));
    steps.push(
        Step::new("gel", format!("On the gel the current pulls every piece towards the far end, and the short ones slip through the mesh faster. From the top: {}.", lengths.iter().map(|l| format!("{l} bp")).collect::<Vec<_>>().join(", ")))
            .a(dna.clone())
            .nums(lengths.iter().map(|&l| l as f64).collect()),
    );
    let out = obj! {
        "sites" => Json::Array(found.iter().map(|(e, s, c)| obj! { "enzyme" => *e, "site" => s + 1, "cut_after" => *c }).collect()),
        "fragments" => Json::Array(frags.iter().map(|&(a, b)| obj! { "from" => a + 1, "to" => b, "length" => b - a }).collect()),
        "gel_band_order" => Json::Array(lengths.iter().map(|&l| Json::from(l)).collect()),
        "total_length" => n,
    };
    Run { process: "digest".into(), dna, steps, out }
}

// ---------------------------------------------------------------- 9. CRISPR-Cas9

/// A guide found in the sequence: where its 20 bases start, the guide itself, and its PAM.
#[derive(Clone, Debug, PartialEq)]
pub struct Guide {
    pub start: usize,
    pub guide: String,
    pub pam: String,
    pub pam_at: usize,
    /// Three bases in from the PAM: where Cas9 cuts both strands.
    pub cut: usize,
}

/// Every 20-base guide in the sequence that is followed by an NGG PAM.
pub fn guides(dna: &str) -> Vec<Guide> {
    let b = dna.as_bytes();
    let mut out = Vec::new();
    if b.len() < 23 {
        return out;
    }
    for k in 0..=b.len() - 23 {
        let pam = &b[k + 20..k + 23];
        if pam[1] == b'G' && pam[2] == b'G' {
            out.push(Guide {
                start: k,
                guide: String::from_utf8_lossy(&b[k..k + 20]).to_string(),
                pam: String::from_utf8_lossy(pam).to_string(),
                pam_at: k + 20,
                cut: k + 17,
            });
        }
    }
    out
}

/// CRISPR-Cas9: find a guide with its PAM, cut, and repair the break — by NHEJ (which loses a few
/// bases) or with a template (which puts letters of your choosing in).
pub fn crispr(dna: &str, template: Option<&str>) -> Run {
    let dna = clean_dna(dna);
    let found = guides(&dna);
    let mut steps = Vec::new();
    let Some(g) = found.first().cloned() else {
        steps.push(Step::new(
            "none",
            "Cas9 cannot work here: nowhere in this sequence do 20 bases stand in front of an NGG tag. Without that tag, called the PAM, Cas9 will not cut even a perfectly matching guide.",
        )
        .a(dna.clone()));
        return Run { process: "crispr".into(), dna, steps, out: obj! { "guides" => 0 } };
    };
    steps.push(
        Step::new("guide", format!("A guide RNA is made to match 20 bases of the DNA, here bases {}–{}: {}. Right after them stands {}, an NGG tag — the PAM — without which Cas9 does nothing.", g.start + 1, g.start + 20, g.guide, g.pam))
            .at(g.start)
            .a(dna.clone())
            .b(to_rna(&g.guide))
            .span(g.start, g.start + 20, "guide")
            .span(g.pam_at, g.pam_at + 3, "pam"),
    );
    steps.push(
        Step::new("bind", format!("Cas9 holds the guide, opens the two strands and lets the guide pair with the matching one. All 20 bases fit, so the enzyme closes on the DNA at base {}.", g.cut + 1))
            .at(g.cut)
            .a(dna.clone())
            .span(g.start, g.start + 20, "guide")
            .span(g.pam_at, g.pam_at + 3, "pam"),
    );
    steps.push(
        Step::new("cut", format!("Its two blades cut both strands three bases in from the PAM, between base {} and base {}. The DNA is now in two pieces.", g.cut, g.cut + 1))
            .at(g.cut)
            .a(dna.clone())
            .span(g.cut, g.cut + 1, "cut"),
    );
    let (repaired, how) = match template {
        Some(t) if !clean_dna(t).is_empty() => {
            let t = clean_dna(t);
            let mut s = dna.clone();
            s.insert_str(g.cut, &t);
            (s, format!("A template is given, so the cell can repair the break by copying from it: {t} is put in at the cut. This is how a chosen change is written into the DNA."))
        }
        _ => {
            let del = 4usize.min(dna.len() - g.cut);
            let mut s = dna.clone();
            s.replace_range(g.cut..g.cut + del, "");
            (s, format!("With no template the cell glues the ends back together in a hurry and loses {del} bases doing it. That is non-homologous end joining, and it usually breaks the gene — which is often the point."))
        }
    };
    let (_, p_before, _) = translate_orf(&dna);
    let (_, p_after, _) = translate_orf(&repaired);
    steps.push(
        Step::new("repair", how)
            .at(g.cut)
            .a(repaired.clone())
            .b(p_after.clone())
            .span(g.cut, (g.cut + 4).min(repaired.len()), "repaired"),
    );
    steps.push(
        Step::new("result", format!("The sequence was {} bases, it is now {}. The protein read from it went from {} amino acids to {}.", dna.len(), repaired.len(), p_before.chars().count(), p_after.chars().count()))
            .a(p_before.clone())
            .b(p_after.clone()),
    );
    let out = obj! {
        "guides" => found.len(),
        "guide" => g.guide.as_str(),
        "guide_rna" => to_rna(&g.guide),
        "pam" => g.pam.as_str(),
        "pam_at" => g.pam_at + 1,
        "cut_after" => g.cut,
        "repair" => if template.is_some() { "template" } else { "nhej" },
        "dna_after" => repaired.as_str(),
        "protein_before" => p_before.as_str(),
        "protein_after" => p_after.as_str(),
    };
    Run { process: "crispr".into(), dna, steps, out }
}

// ---------------------------------------------------------------- 10. compare

/// Comparing two sequences is the work of the Alignment tab and the algorithms of this view: this
/// hands over to them rather than doing it again.
pub fn compare(dna: &str) -> Run {
    let dna = clean_dna(dna);
    let other = revcomp(&dna);
    let steps = vec![
        Step::new("handover", "Comparing two sequences is the Alignment tab's work: Needleman–Wunsch, Smith–Waterman, Gotoh and the rest are already there, with their tables traced step by step. Press the button to take this sequence over to them.")
            .a(dna.clone())
            .b(other.clone()),
    ];
    let out = obj! { "a" => dna.as_str(), "b" => other.as_str(), "hand_off" => "alignment" };
    Run { process: "compare".into(), dna, steps, out }
}

// ---------------------------------------------------------------- the whole set

/// What each process opens with, so nothing starts empty. The sequences are built to show what
/// the process does: a promoter and a gene, GT…AG introns, the enzymes' own words, an NGG PAM.
pub fn example(process: &str) -> &'static str {
    match process {
        // A promoter, then a gene that starts with ATG and ends with a stop codon.
        "transcription" => "GCGCTATAAAAGGCGCCATGGCTAGCAAGGGCGAGGAACTGTTCACCGGCTAA",
        // Two exons with a GT…AG intron between them.
        "splicing" => "ATGGCTAGCAAGGGTAAGTCTTTCCTTCCTCCTTTTACAGGGCGAGGAACTGTTCACCGGCTAA",
        "translation" => "ATGGTGCACCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGTAA",
        "folding" => "ATGGCTGTTCTGATTATGTTCTGGGCTAAGGACGAAAAGCTGGTTGCTTAA",
        // Human beta-globin, the first codons: GAG at codon 6 is the one sickle-cell changes.
        "mutation" => "ATGGTGCACCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAG",
        "pcr" => "ATGGCTAGCAAGGGCGAGGAACTGTTCACCGGCGTTGTGCCCATCCTGGTCGAG",
        // One site each for EcoRI, BamHI and HindIII.
        "digest" => "ATGCGTAGCGAATTCTTGCAACGGATCCTTAGCGTACCAAGCTTGCGTAACGT",
        "crispr" => "ATGGCTAGCAAGGGCGAGGAACTGTGGCCCATCCTGGTCGAGCTGGACGGCGAC",
        "compare" => "ATGGCTAGCAAGGGCGAGGAACTGTTCACCGGC",
        // Replication and anything else: a plain piece, long enough for several Okazaki fragments.
        _ => "ATGGCTAGCAAGGGCGAGGAACTGTTCACCGGCGTTGTGCCCATCCTGGTCGAGCTGGACGGCGAC",
    }
}

/// Run one process. `kind`, `position` and `base` are only read by the mutation process; `extra`
/// is the CRISPR repair template.
pub fn run(process: &str, dna: &str, kind: &str, position: usize, base: Option<char>, extra: Option<&str>) -> Run {
    let dna = if clean_dna(dna).is_empty() { example(process).to_string() } else { clean_dna(dna) };
    match process {
        "replication" => replication(&dna),
        "transcription" => transcription(&dna),
        "splicing" => splicing(&dna),
        "translation" => translation(&dna),
        "folding" => folding(&dna),
        "mutation" => mutation(&dna, kind, position, base),
        "pcr" => pcr(&dna, 6),
        "digest" => digest(&dna),
        "crispr" => crispr(&dna, extra),
        _ => compare(&dna),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard genetic code, written out another way, to check the table it is read from.
    fn reference_code() -> std::collections::HashMap<&'static str, char> {
        let groups: [(&str, &str); 21] = [
            ("F", "TTT TTC"),
            ("L", "TTA TTG CTT CTC CTA CTG"),
            ("I", "ATT ATC ATA"),
            ("M", "ATG"),
            ("V", "GTT GTC GTA GTG"),
            ("S", "TCT TCC TCA TCG AGT AGC"),
            ("P", "CCT CCC CCA CCG"),
            ("T", "ACT ACC ACA ACG"),
            ("A", "GCT GCC GCA GCG"),
            ("Y", "TAT TAC"),
            ("H", "CAT CAC"),
            ("Q", "CAA CAG"),
            ("N", "AAT AAC"),
            ("K", "AAA AAG"),
            ("D", "GAT GAC"),
            ("E", "GAA GAG"),
            ("C", "TGT TGC"),
            ("W", "TGG"),
            ("R", "CGT CGC CGA CGG AGA AGG"),
            ("G", "GGT GGC GGA GGG"),
            ("*", "TAA TAG TGA"),
        ];
        let mut m = std::collections::HashMap::new();
        for (aa, codons) in groups {
            for c in codons.split_whitespace() {
                m.insert(c, aa.chars().next().unwrap());
            }
        }
        m
    }

    #[test]
    fn all_sixty_four_codons_are_the_standard_code() {
        let want = reference_code();
        assert_eq!(want.len(), 64);
        for (codon, aa) in &want {
            assert_eq!(codon_aa(codon), *aa, "DNA codon {codon}");
            assert_eq!(codon_aa(&to_rna(codon)), *aa, "RNA codon {codon}");
        }
        assert_eq!(codon_aa("AUG"), 'M');
        assert_eq!(codon_aa("UAA"), '*');
        assert_eq!(codon_aa("NNN"), 'X');
        // The anticodon pairs base for base with the codon.
        assert_eq!(anticodon("AUG"), "UAC");
        assert_eq!(anticodon("GCU"), "CGA");
    }

    #[test]
    fn complement_and_frames() {
        assert_eq!(complement_str("ACGT"), "TGCA");
        assert_eq!(revcomp("AAAGGGTTTCCC"), "GGGAAACCCTTT");
        assert_eq!(revcomp(&revcomp("GATTACA")), "GATTACA");
        assert_eq!(to_rna("ACGT"), "ACGU");
        assert_eq!(to_dna("ACGU"), "ACGT");
        assert_eq!(clean_dna("ac g-tN u"), "ACGTT");
        // Three reading frames of one strand, each read as whole codons.
        let f = reading_frames("ATGGCTTAA");
        assert_eq!(f[0], "MA*");
        assert_eq!(f[1], "WL");
        assert_eq!(f[2], "GL");
        // A protein stops at the first stop codon and does not include it.
        let (p, stopped) = translate_from("ATGGCTTAAGGG", 0);
        assert_eq!((p.as_str(), stopped), ("MA", true));
        assert_eq!(find_start("CCCATGGG", 0), Some(3));
    }

    #[test]
    fn human_insulin_and_beta_globin_translate() {
        // The first codons of human insulin's signal peptide: MALWMRLLPLLALLALWGPDPAAA.
        let ins = "ATGGCCCTGTGGATGCGCCTCCTGCCCCTGCTGGCGCTGCTGGCCCTCTGGGGACCTGACCCAGCCGCAGCC";
        let (start, protein, _) = translate_orf(ins);
        assert_eq!(start, 0);
        assert_eq!(protein, "MALWMRLLPLLALLALWGPDPAAA");
        // Human beta-globin starts MVHLTPEEKSAVTALWGK.
        let hbb = "ATGGTGCACCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAG";
        assert_eq!(translate_orf(hbb).1, "MVHLTPEEKSAVTALWGK");
    }

    #[test]
    fn sickle_cell_is_a_missense_at_codon_six() {
        // GAG → GTG at the seventh codon here (codon 6 of the mature protein, after the starting
        // methionine is cut off): glutamate becomes valine — the sickle-cell mutation.
        let hbb = "ATGGTGCACCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAG";
        let m = mutate(hbb, "substitution", 20, Some('T')).unwrap();
        assert_eq!(m.class, MutClass::Missense);
        assert_eq!(m.before_protein, "MVHLTPEEKSAVTALWGK");
        assert_eq!(m.after_protein, "MVHLTPVEKSAVTALWGK");
        assert_eq!(m.changed_at, Some((7, 'E', 'V')));
        assert_eq!(&m.after_dna[18..21], "GTG");
        // A third-base change that keeps the amino acid is silent.
        let silent = mutate(hbb, "substitution", 6, Some('T')).unwrap();
        assert_eq!(silent.class, MutClass::Silent);
        assert_eq!(silent.before_protein, silent.after_protein);
        // One base out shifts the frame.
        let fs = mutate(hbb, "deletion", 10, None).unwrap();
        assert_eq!(fs.class, MutClass::Frameshift);
        assert_ne!(fs.after_protein, fs.before_protein);
        assert_eq!(fs.after_dna.len(), hbb.len() - 1);
        let ins = mutate(hbb, "insertion", 10, Some('A')).unwrap();
        assert_eq!(ins.after_dna.len(), hbb.len() + 1);
        // A new stop codon cuts the protein short: TGG (W, codon 16) → TGA.
        let non = mutate(hbb, "substitution", 48, Some('A')).unwrap();
        assert_eq!(non.class, MutClass::Nonsense);
        assert_eq!(non.after_protein, "MVHLTPEEKSAVTAL");
        assert!(mutate(hbb, "substitution", 0, None).is_err());
        assert!(mutate(hbb, "chimera", 3, None).is_err());
        assert!(mutate(hbb, "substitution", 3, Some('X')).is_err());
    }

    #[test]
    fn replication_copies_every_base() {
        let r = replication("ATGCGTACGTTACGGCATTAGCCAT");
        assert_eq!(r.out.get("faithful").and_then(Json::as_bool), Some(true));
        assert_eq!(r.out.get("new_leading").and_then(Json::as_str), Some(complement_str("ATGCGTACGTTACGGCATTAGCCAT").as_str()));
        assert_eq!(r.out.get("okazaki_fragments").and_then(Json::as_i64), Some(3)); // 25 bases, 12 at a time
        assert!(r.steps.iter().any(|s| s.stage == "ligase"));
        assert!(r.steps.iter().filter(|s| s.stage == "okazaki").count() == 3);
    }

    #[test]
    fn transcription_finds_the_promoter_and_writes_rna() {
        let dna = example("transcription");
        let r = transcription(dna);
        let t = find_tata(dna).unwrap();
        assert_eq!(r.out.get("promoter_tata").and_then(Json::as_i64), Some(t as i64 + 1));
        let rna = r.out.get("mrna").and_then(Json::as_str).unwrap();
        assert!(!rna.contains('T') && rna.contains('U'));
        assert_eq!(rna, to_rna(&dna[t + 10..]));
        // The RNA really carries the gene: it translates to a protein ending at a stop codon.
        let (_, p, stopped) = translate_orf(rna);
        assert!(stopped && p.starts_with('M'), "{p}");
    }

    #[test]
    fn splicing_takes_out_gt_ag_introns() {
        let dna = example("splicing");
        let introns = find_introns(dna);
        assert!(!introns.is_empty());
        for &(s, e) in &introns {
            assert_eq!(&dna[s..s + 2], "GT");
            assert_eq!(&dna[e - 2..e], "AG");
            assert!(e - s >= MIN_INTRON);
        }
        let r = splicing(dna);
        let mature = r.out.get("mature_mrna").and_then(Json::as_str).unwrap();
        let lost: usize = introns.iter().map(|&(s, e)| e - s).sum();
        assert_eq!(mature.len(), dna.len() - lost);
        assert!(r.out.get("with_cap_and_tail").and_then(Json::as_str).unwrap().starts_with("m7G"));
        assert!(r.out.get("with_cap_and_tail").and_then(Json::as_str).unwrap().ends_with("AAAAAAAAAA"));
    }

    #[test]
    fn translation_walks_codon_by_codon() {
        let r = translation("CCCATGGTGCACTAAGGG");
        assert_eq!(r.out.get("protein").and_then(Json::as_str), Some("MVH"));
        assert_eq!(r.out.get("start").and_then(Json::as_i64), Some(4));
        assert_eq!(r.out.get("stopped_at_stop_codon").and_then(Json::as_bool), Some(true));
        let codons: Vec<&Step> = r.steps.iter().filter(|s| s.stage == "codon").collect();
        assert_eq!(codons.len(), 3);
        assert!(codons[1].note.contains("Val") && codons[1].note.contains("CAC"), "{}", codons[1].note);
        assert!(r.steps.last().unwrap().stage == "stop");
    }

    #[test]
    fn folding_is_self_avoiding_and_buries_the_hydrophobic_parts() {
        let (f, track) = fold_chain("MAVLIMFWAKDEKLVA", 4000);
        assert_eq!(f.points.len(), 16);
        assert!(self_avoiding(&f.points), "the chain crosses itself");
        for w in f.points.windows(2) {
            assert_eq!((w[0].0 - w[1].0).abs() + (w[0].1 - w[1].1).abs(), 1, "the chain breaks");
        }
        assert!(f.energy < 0, "no hydrophobic contacts at all: {:?}", f.energy);
        assert!(track.len() > 2);
        // The same chain folds the same way every time.
        assert_eq!(fold_chain("MAVLIMFWAKDEKLVA", 4000).0, f);
        // Energy is really minus the number of touching H pairs.
        let h: Vec<bool> = "MAVLIMFWAKDEKLVA".chars().map(hydrophobic).collect();
        assert_eq!(fold_energy(&f.points, &h).0, -(f.contacts.len() as i32));
        assert!(hydrophobic('V') && !hydrophobic('K'));
    }

    #[test]
    fn digest_cuts_the_real_sites_and_sorts_the_gel() {
        let dna = example("digest");
        let s = sites(dna);
        assert_eq!(s.len(), 3);
        assert_eq!(s.iter().map(|x| x.0).collect::<Vec<_>>(), vec!["EcoRI", "BamHI", "HindIII"]);
        for (name, at, cut) in &s {
            let word = ENZYMES.iter().find(|e| e.0 == *name).unwrap().1;
            assert_eq!(&dna[*at..at + word.len()], word);
            assert_eq!(*cut, at + 1);
        }
        let r = digest(dna);
        let lens: Vec<i64> = r.out.get("fragments").and_then(Json::as_array).unwrap().iter().filter_map(|f| f.get("length").and_then(Json::as_i64)).collect();
        assert_eq!(lens.iter().sum::<i64>(), dna.len() as i64);
        assert_eq!(lens, vec![10, 13, 16, 14]);
        let gel: Vec<i64> = r.out.get("gel_band_order").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_i64).collect();
        assert_eq!(gel, vec![16, 14, 13, 10]);
        // Nothing to cut: the DNA stays whole.
        let whole = digest("ATATATATATATATAT");
        assert_eq!(whole.out.get("fragments").and_then(Json::as_array).map(|a| a.len()), Some(1));
    }

    #[test]
    fn crispr_needs_an_ngg_pam() {
        let dna = example("crispr");
        let g = guides(dna);
        assert!(!g.is_empty());
        for x in &g {
            assert_eq!(x.guide.len(), 20);
            assert_eq!(&dna[x.pam_at..x.pam_at + 3], x.pam);
            assert!(x.pam.as_bytes()[1] == b'G' && x.pam.as_bytes()[2] == b'G', "{} is not an NGG PAM", x.pam);
            assert_eq!(x.cut, x.start + 17);
            assert_eq!(&dna[x.start..x.start + 20], x.guide);
        }
        // No PAM anywhere: Cas9 does nothing.
        assert!(guides("ATATATATATATATATATATATATAT").is_empty());
        let r = crispr(dna, None);
        let after = r.out.get("dna_after").and_then(Json::as_str).unwrap();
        assert_eq!(after.len(), dna.len() - 4);
        let with = crispr(dna, Some("GGGCCC"));
        assert_eq!(with.out.get("dna_after").and_then(Json::as_str).unwrap().len(), dna.len() + 6);
        assert_eq!(with.out.get("repair").and_then(Json::as_str), Some("template"));
        let none = crispr("ATATATATATATATATATATATATAT", None);
        assert_eq!(none.steps.len(), 1);
        assert_eq!(none.steps[0].stage, "none");
    }

    #[test]
    fn pcr_doubles_each_cycle() {
        let r = pcr(example("pcr"), 6);
        assert_eq!(r.out.get("copies").and_then(Json::as_f64), Some(64.0));
        assert_eq!(r.out.get("exact_length_copies").and_then(Json::as_f64), Some(52.0));
        assert_eq!(r.steps.iter().filter(|s| s.stage == "denature").count(), 6);
        assert_eq!(r.steps.iter().filter(|s| s.stage == "extend").count(), 6);
        let fwd = r.out.get("forward_primer").and_then(Json::as_str).unwrap();
        assert_eq!(fwd, &example("pcr")[..PRIMER]);
        assert_eq!(r.out.get("reverse_primer").and_then(Json::as_str).unwrap(), revcomp(&example("pcr")[example("pcr").len() - PRIMER..]));
    }

    #[test]
    fn every_process_runs_on_its_example_and_has_steps() {
        for p in PROCESSES {
            let r = run(p, "", "substitution", 17, None, None);
            assert_eq!(r.process, p);
            assert!(!r.steps.is_empty(), "{p} has no steps");
            assert!(r.steps.iter().all(|s| s.note.len() > 20), "{p} has a step with no explanation");
            assert!(!clean_dna(&r.dna).is_empty(), "{p} has no sequence");
            // An empty sequence still gives the example, never an empty page.
            assert_eq!(r.dna, example(p));
        }
        assert_eq!(PROCESSES.len(), PROCESS_NAMES.len());
        assert_eq!(PROCESSES.len(), PROCESS_ABOUT.len());
    }
}
