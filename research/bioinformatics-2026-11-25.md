# Bioinformatics tab (ROADMAP 6v), first round — 2026-11-25

All code is ours (no crates, no downloads, no public databases). Fixtures are synthetic and made
locally: `native/.work/bio/scripts/mk_fix.py` (FASTA, FASTQ.gz via Python's gzip, SAM, VCF, GFF3,
BED, PDB, mmCIF, Newick) and `mk_esm.py` (a tiny random `EsmForMaskedLM` from `transformers`
5.19 / torch 2.14 in the repo `.venv`, plus torch reference outputs).

## Where things live

| Piece | File |
|---|---|
| Formats, QC, gzip/BGZF | `native/crates/core/src/bio.rs` |
| Algorithms + registry adapter | `native/crates/analysis/src/bio.rs` |
| ESM protein LM runner | `native/crates/engine/src/bio_esm.rs` |
| Studio view (Data → Bioinformatics) | `native/crates/studio/src/views/bio.rs` |
| CLI | `native/crates/cli/src/bio_cmd.rs` (`modeldive bio open|algo|esm`) |

## Checks and their references

- NW `GATTACA`/`GCATGCU` (1/−1/−1) = 0 and SW `TGTTACGG`/`GGTTGACTA` (3/−3/−2) = 13, `GTT-AC`/`GTTGAC`:
  the textbook (Wikipedia) worked examples.
- Gotoh with open = 0 equals linear NW on several pairs; every Gotoh alignment re-scores to its
  claimed score under the affine model; a long indel comes out as one gap. (A first version broke
  ties by exact float equality after subtraction and produced split gaps — fixed with a relative
  tolerance in the traceback.)
- FM-index: BWT of `abracadabra$` = `ard$rcaaaabb`; locate equals naive search on random DNA.
  Seed-and-extend places a 50-mer with one mismatch at its true offset.
- de Bruijn (k = 15) rebuilds a 120-bp random genome from 20-bp reads exactly.
- NJ on the Saitou–Nei/Wikipedia 5-taxon matrix gives leaf branches a 2, b 3, c 4, d 2, e 1; UPGMA on
  the Wikipedia 5S rRNA matrix gives a/b 8.5, c/d 14, e 11, ultrametric depth 16.5.
- HMM Viterbi path and log-probability, and forward log-likelihood, equal brute-force enumeration
  over all 2^6 paths of the dishonest-casino model.
- Gibbs sampler recovers a planted 8-mer in 8 random 40-mers (seeded, 10 restarts).
- Nussinov: `GGGAAAUCC` → 3 pairs; `GGGGAAAACCCC` → `((((....))))`. Simplified Zuker gives the same
  hairpin with negative MFE; poly-A stays unfolded at 0.
- Kabsch (Horn quaternion form): rotated + translated helix superposes to RMSD < 1e-6.
- Single cell on synthetic 3-type counts: CP10k+log1p → dispersion HVG → PCA → kNN(15) →
  Louvain-lite → 3 communities, ARI 1.0.
- ESM runner vs torch on the tiny fixture: logits, last hidden state, contact-head probabilities
  max |Δ| < 1e-4, last-layer mean attention < 1e-5, masked-position logits < 1e-4.

## Approximations (said so in the entries' expert notes)

- Zuker: rough Turner-like stacking (pair-strength average), length-based hairpin / bulge /
  interior penalties, linear multiloop; no dangles, terminal mismatches, special hairpins or
  coaxial stacking. Energies are not comparable to ViennaRNA.
- Profile HMM: emissions counted from the MSA with +1 pseudocounts; transitions fixed, not
  estimated; global (not local/glocal) Viterbi.
- Louvain-lite: local moving + one greedy merge pass, not multi-level aggregation; Leiden's
  refinement step is not implemented.
- Banded alignment fills only the band but stores the full table (for the view).
- Suffix array by direct sort (demo sizes).
- de Bruijn: no error correction, tips or bubbles; one Eulerian walk per component.
- BAM: reader handles BGZF and the core record fields (no aux tags, no index); the writer emits
  stored-deflate BGZF. BAM round-trip was tested only against our own writer (pysam is not in the
  .venv), so an htslib-written BAM is untested. CRAM, BCF, mzML, h5ad: not done.
- gzip: multi-member plain gzip reads only the first member (BGZF members are all read).

## Model families

| Family | Status |
|---|---|
| ESM-2 style (`model_type: esm`, rotary) masked LM | runs natively; logits, attention, contact head, embeddings, masked-marginal mutation scan, pseudo-log-likelihood |
| ESM-1b / ESM-1v (absolute positions) | gap: refused with a message |
| ESMFold, ESM-C, ESM-3, AlphaFold/OpenFold trunks | gap: need new runners (folding trunk, structure module) |
| Nucleotide Transformer, DNABERT(-2), HyenaDNA, Evo/StripedHyena, Caduceus | recognised by family tables where listed; not run (DNABERT-2 needs ALiBi BERT; Hyena/Evo need long-conv runners) |
| Molecular GNNs (SchNet, DimeNet, MACE) | gap: the GNN runner covers message-passing graphs, not 3-D equivariant ones |
| Single-cell models (scGPT, Geneformer, scVI) | gap: Geneformer is BERT-like (could reuse the encoder runner with its rank-value tokeniser); scGPT/scVI need new runners |


## Round two (2026-11-26)

Reference checks (all synthetic, generated locally; no downloads):

- Karlin–Altschul λ: 1/−3 = 1.374 (NCBI blastn table, ungapped); 1/−2 matches the closed form
  ln((3+√21)/2); 2/−3 = 0.6337 by independent bisection (NCBI's 0.55 for 2/−3 did not match the
  ungapped root, so it is not used). E = K·m·n·e^(−λS) checked exactly; K from NCBI tables for
  standard scores, ≈0.1 otherwise (flagged in the result).
- Progressive MSA: two sequences give exactly the pairwise NW score; rows keep their sequences.
- ML phylogeny: JC69 optimised branch length equals −¾ln(1−4p/3); NNI recovers the simulated
  5-taxon topology under JC69 and K80 (κ = 4); likelihood ≥ that of the true tree.
- OLC reassembles a 300 bp genome exactly; the pileup caller finds the planted het/hom SNVs.
- Leiden: planted partitions (4×20) ARI > 0.95 for five seeds, every community connected; two
  triangles joined by an edge give Q = 5/14 exactly.
- Turner: WC stacks are Turner 2004 (= Xia 1998), GGGGAAAACCCC = 3×(−3.26) + 5.6; the DP
  minimum equals the loop-decomposition evaluator on its own structure. Simplified: G·U stacks
  averaged (−1.0), no 1×1/1×2/2×2 tables, no terminal mismatches, tetraloop bonuses, dangles or
  coaxial stacking; multiloop a = 9.3, b = 0, c = −0.9. Energies are therefore approximate and
  not comparable to ViennaRNA.
- BAI: built for a 4000-read, multi-block BAM from our writer; region fetches equal a full scan
  and inflate fewer blocks. Not checked against samtools-made indexes (no samtools/pysam here).
- BCF: round trip with our writer plus one hand-assembled record per the VCF 4.3 §6 layout; not
  checked against bcftools output.
- h5ad: files written by h5py (system anaconda) following the AnnData spec, dense, CSR and
  `libver="latest"`; read back exactly. Real AnnData-written files untested (no anndata package).
- mzML: stdlib-written file (zlib 64-bit m/z, raw/zlib 32-bit intensities, RT in minutes).
- Encoders: DNABERT-style and Geneformer-style tiny random BERT MLMs (transformers 5.19 in
  .venv) vs torch: max relative difference 5.2e-7 and 3.6e-7 (logits and last hidden).

## Round three (2026-11-26)

All code remains zero-crate native Rust; all fixtures are synthetic and generated locally (no
downloads, no public databases).

### What changed

- **Structure viewer on `f3d::Stage`** (`studio/src/views/bio_mol3d.rs`, `views/bio.rs`): replaced
  the custom 2-D projection as the default with `f3d::Stage::with_nav()` (Metal `CAMetalLayer` on
  macOS, CPU canvas elsewhere; flat 2-D toggle retained). Scene uses `style = "world"` so the
  shared `f3d_labels` system draws non-overlapping residue chips (`M1`, `K2`, …) with leader lines
  and the shared `Labels: all / hover & selection / off` control (`L` key / `scene` op `labels`),
  plus `f3d_focus` find bar, double-click focus, Esc step-out, pin board, and walk-inside.
  Combinable layers: cartoon ribbon (Catmull–Rom through C-alpha; helices magenta, beta strands
  golden flat blocks, coil silver; secondary structure from PDB `HELIX`/`SHEET` records or C-alpha
  geometry fallback), CPK heavy-atom sticks (2 Å grid-hashed covalent bonds), translucent
  van-der-Waals surface spheres, residue contacts, ESM per-residue attention halos, and
  mutation-sensitivity columns. The same scene feeds `View::scene` for the headset; clicking any
  residue or ribbon segment picks it and highlights its row in the Contact Map.
- **Indexed genome browser at scale** (`core/src/bio_index.rs`, `studio/src/views/bio_genome.rs`):
  streaming block-by-block `Bgzf`, `IndexedBam` (loads `.bai` or builds it in one streaming pass),
  and `Tabix` (`.tbi` read/write/streaming build for bgzip VCF/GFF/BED; when `.tbi` exists, open
  reads only leading meta lines). `bio_genome.rs` opens files > 64 MiB (or with an adjacent
  `.bai`/`.tbi`) via index, refreshes only the visible window (±50% margin, capped at 2 Mb span),
  and computes binned coverage directly over `[start, end)` in O(reads_in_window + bins) without a
  chromosome-wide allocation (fixing blank coverage past 5 Mb on gigabase chromosomes).
- **Scale check (~1 GB synthetic BAM)**: `native/.work/bio3/scripts/mk_big.py` generated a
  914,793,244-byte (914.8 MB, 14,007 BGZF blocks, ~4.6 M reads on a 2 Gb `chr1`) coordinate-sorted
  BAM (`big.bam`, deleted after verification to reclaim disk space). Measured directly on the
  release test binary with `/usr/bin/time -l`:
  - Streaming BAI build: **306.2 ms** warm (995.8 ms cold), **53.0 MiB** peak memory footprint
    (57.7 MiB max RSS, <6% of file size), producing a 4.28 MB `.bai`.
  - Open with `.bai`: **3.94 ms**.
  - Region fetches (`chr1:100,000-120,000`, `chr1:500,000,000-500,020,000`,
    `chr1:1,000,000,000-1,000,020,000`, `chr1:1,995,000,000-1,995,020,000`): **0.28–0.41 ms**,
    46–47 reads each, inflating **1–2 of 14,007 BGZF blocks**.
  - Genome browser rendered `big.bam` at `chr1:1,000,000,000-1,000,020,000` in both English light
    and Arabic dark (~72.5 MB app RAM).
- **Interop checks** (`native/.work/bio3/scripts/mk_interop.py`, tested by
  `core::bio_index::tests::interop_python_bam_bai_tbi_bcf`):
  - Independent Python stdlib (`zlib` deflate level 6 + `struct`, written straight from SAMv1 /
    tabix / VCFv4.3 §6, zero ModelDive code) fixtures `py.bam` (16,870 reads) + `py.bam.bai`,
    `py.vcf.gz` (826 variants) + `py.vcf.gz.tbi`, and `py.bcf` (25 multi-sample records with
    int8/16/32 DP, float AF, GT, GQ, FILTER). All full-read counts, first-record fields/aux tags,
    3 BAM/BAI region fetches, streaming-rebuilt BAI agreement, TBI open block bound (≤ 2 blocks),
    TBI region fetch positions, and all 25 BCF records match `expect.json`.
  - `h5ad` continues to pass against real `libhdf5` via `/opt/anaconda3/bin/python3` `h5py 3.11.0`
    (`bio_h5ad::tests::h5ad_dense_and_sparse`).
  - **Honest gap**: `samtools`, `bcftools`, `tabix`, `pysam`, `anndata`, and `pyteomics` are not
    installed on this machine (and no downloads are permitted), so BAM/BAI/TBI/BCF/mzML fixtures
    are independent spec-based Python stdlib writers rather than htslib/pyteomics outputs, and
    `h5ad` is checked against `h5py` rather than `anndata`.
- **Polish, hand-off, Arabic RTL, translations**:
  - `h5ad` → `Datasets 3-D` hand-off (`Bio::hand_off`, button `"Open in Datasets 3-D"`, action
    `datasets3d`): exports `cell,label,cluster,pc1..pc10` CSV under `<settings>/bio/` and switches
    to `Datasets 3-D` with `open { method: "umap" }`; verified both in unit test and live click
    snapshot (90 of 90 PBMC cells, 3 clusters, 14.3 ms/frame).
  - Subtitle lists `h5ad` and `mzML`. All 156 bio UI strings and 25 bio algorithm names, problems,
    and beginner descriptions are present in all 24 translation files (`assets/lang/*.tsv`).
  - Arabic RTL visually verified across Structure (light/dark + live 3-D click picking `GLN 45` →
    Contact Map row highlight), Alignment (live pointer drag brushing columns 2–6 → DP path
    highlight), Genome browser (`big.bam` dark + `py.bam`), Files (`h5ad`, `mzML`), and Algorithms.
  - CRAM: **not implemented**; `bio::sniff` now recognises `.cram` / `CRAM` magic and returns an
    explicit unsupported-format error recommending conversion to BAM.
- **Turner 2004 rules + gapped BLAST**:
  - `analysis/src/bio3.rs` (`zuker_turner`): adds hairpin terminal mismatches (approximated via
    Turner 1999/2004 dangles on the closing pair) + first-mismatch bonuses (`UU −0.9`, `GA −0.8`,
    `GG −0.8`), special `GGG·U` closure (`−2.2`), all-C loop penalty, 12 special tetraloops
    (`−3.0` Turner-1999-style bonus), interior first-mismatch bonuses and 1×1 `GG` bonus, Ninio
    asymmetry capped at 3.0 kcal/mol, and `-d2` exterior/multiloop dangles. Verified by hand sums
    and DP-vs-`eval_structure` consistency across hairpins, tetraloops, 1-nt/2-nt bulges, 1×1/2×2
    interior loops, Ninio cap, and 3-way multiloops. Still approximate vs ViennaRNA: G·U stacks
    averaged (`−1.0`), NNDB rules used instead of full 1×1/1×2/2×2 lookup tables, no coaxial
    stacking.
  - `analysis/src/bio2.rs` (`xdrop_gapped`, `blast_gapped`): affine-gap X-drop extension both ways
    from HSP midpoint, exposed in `bio.blast` registry entry; tested bridging both 3-bp query
    deletions (`D`, exact score 102) and 3-bp query insertions (`I`, exact score 109) with
    `ops_score` equality against the DP score. Still reuses ungapped λ, K for gapped E-values
    (exact for NCBI `1/−3` with `5/2`, approximate for other score matrices).

## Round four (2026-11-27)

All code remains zero-crate native Rust; all fixtures are synthetic and generated locally (no
downloads, no public databases).

### What changed

- **Native CRAM v3.0 reader** (`core/src/bio_cram.rs`, wired via `#[path = "bio_cram.rs"] pub mod cram;`
  inside `core/src/bio.rs`, `studio/src/views/bio.rs`, `studio/src/views/bio_genome.rs`):
  - Parses the 26-byte CRAM v3.0 file definition (`CRAM\x03\x00` + 20-byte file ID), ITF-8 / LTF-8
    variable-length integers, IEEE 802.3 CRC32 verification on every container header and block,
    and official CRAM v3.0 EOF container (`ref_seq_id == -1`, `starting_pos == 0x00454f46`).
  - Supports all 5 CRAM v3.0 block compression methods: `0` raw, `1` gzip (`core::bio::gunzip`),
    `2` bzip2 (`core::codec::bzip2`), `3` LZMA/XZ (`core::codec::xz`), and `4` native **rANS 4x8**
    interleaved 4-way 32-bit decoder for both **order-0** and **order-1** (with RLE frequency tables).
  - Decodes `FILE_HEADER` (SAM `@SQ` contigs and `@RG` read groups), `COMPRESSION_HEADER`
    (preservation map `RN`/`AP`/`RR`/`SM`/`TD`, data series encoding map, tag encoding map),
    `MAPPED_SLICE` (single-ref, multi-ref `-2`, unmapped `-1`, and embedded slice reference blocks),
    `CORE_DATA` MSB-first bitstream, and `EXTERNAL_DATA` streams.
  - Supports all CRAM v3.0 data series codecs (`NULL`, `EXTERNAL`, `GOLOMB`, canonical `HUFFMAN`
    incl. 0-bit single-symbol constants, `BYTE_ARRAY_LEN`, `BYTE_ARRAY_STOP`, `BETA`, `SUBEXP`,
    `GOLOMB_RICE`, `GAMMA`) and reconstructs full `SamRec` records across all 12 read features
    (`X`, `B`, `b`, `I`, `i`, `D`, `N`, `S`, `H`, `P`, `Q`, `q`), detached (`MF`) & in-slice (`NF`)
    mate flags, read groups (`RG`), and typed auxiliary tags (`TD`/`TL`).
  - Wired into `core::bio::summarize()`, `Bio::open()`, and `views/bio_genome.rs`: uses any loaded
    FASTA reference immediately, automatically re-decodes CRAM if the matching FASTA is opened
    afterwards, supports embedded-reference and reference-free (`RR=0`) CRAMs directly, and flags
    missing-reference slices cleanly without crashing.
  - **Independent verification** (`native/.work/closing_bio/mk_cram.py`, Python stdlib only, straight
    from the GA4GH CRAM v3.0 spec): generates `reads_full.cram` (all 6 codec paths `raw`/`gzip`/`bzip2`/`lzma`/`rans0`/`rans1`,
    non-identity `SM`, `HUFFMAN`/`BETA`/`SUBEXP`/`GOLOMB`/`BYTE_ARRAY_LEN`/`BYTE_ARRAY_STOP`/`EXTERNAL`,
    all 12 features, `NF` + `MF` mates, aux tags, mapped + unmapped containers), `reads_embedded.cram`,
    `reads_noref.cram`, `reads_browser.cram` (48 reads over 600 bp `chr1` with planted hom/het SNVs,
    3-bp deletion, 2-bp insertion), and `rans_edges.json` (14 boundary payloads incl. empty, 1–7 B,
    all 256 byte values, `0x00`/`0xff` runs for both order-0 and order-1). Every recovered field
    matches `expect.json` identically; CRC32 tampering is rejected; visually verified in EN/AR light
    and dark snapshots (`native/.work/closing_bio/snaps/`).
- **Full Turner 2004 RNA folding tables & coaxial stacking** (`analysis/src/bio3.rs`):
  - Complete exact **6×6 base-pair stacking table** (`STACK`: all 10 WC + all 11 unique G·U stacks,
    including `5'-GU/3'-UG = +1.29`, `5'-UG/3'-GU = +0.30`, `5'-GG/3'-UU = -0.50`, exact strand-reversal
    symmetry across all 36 entries).
  - Full 30-nt hairpin / bulge / interior initiation tables + Jacobson–Stockmayer extrapolation.
  - Complete 6×4×4 hairpin terminal mismatch table (`TSTACKH`), multiloop/coaxial terminal mismatch
    table (`TSTACKM`), and interior mismatch tables (`TSTACKI`, `TSTACKI_1N`).
  - NNDB special hairpin loops: triloops (`CAACG +6.8`, `GUUAC +6.9`), 30 special tetraloops
    (`CUUCGG +0.9`, `CGAAAG +1.1`, `GGAAAC +1.5`, `CGAGAG +2.1`, `UGAAAG +2.5`, …), and 4 IRE
    hexaloops (`ACAGUACU +2.8`, `ACAGUGCU +2.9`, `ACAGUGUU +3.6`, `ACAGUGAU +3.6`).
  - Precomputed `OnceLock` interior lookup tables: `INT11` (576 entries, exact strand-reversal symmetry),
    `INT21` (2,304 entries, exact 180° 1×2/2×1 rotation symmetry), and `INT22` (9,216 entries, exact
    strand-reversal symmetry, including measured sheared `5'-GA/3'-AG` and iminated `5'-AG/3'-GA`
    tandem mismatches).
  - **Flush and mismatch-mediated coaxial stacking** in both multiloops (`wc`, `wm`, `wm2`, and closing-helix
    coaxial stacks) and exterior loops, matched by an exact 2-state $O(m)$ branch-chain DP in
    `eval_structure`. Verified `< 1e-9` kcal/mol DP-vs-`eval_structure` agreement across 13 structured
    multi-domain RNAs (including 3-way & 4-way multiloops) and 20 seeded random RNAs (lengths 24–44 nt).
- **Honest limits**:
  - CRAM v3.0 only (CRAM v3.1 codecs such as rANS Nx16, FQZcomp, name tokeniser, and arithmetic coding
    are not implemented); no `.crai` indexed random-access CRAM streaming yet; no external reference
    download/MD5 ENA fetch (offline-only by design); interop is verified against our independent
    spec-based Python stdlib writer rather than `samtools`/`htslib` (not installed locally).
  - Turner 2004: `INT11`/`INT21`/`INT22` combine published experimentally measured symmetric entries
    with the published Mathews et al. (2004) / Xia et al. (1997) / Schroeder & Turner (2000) averaging
    and predictive rules rather than importing ViennaRNA's raw `.par` file; `RNAfold` is not installed
    locally for binary energy diffing.

## Round five (2026-11-27)

All code remains zero-crate native Rust; all fixtures are synthetic and generated locally (no
downloads, no public databases).

### What changed

- **CRAM v3.1 block codecs (`core/src/bio_cram.rs`)**:
  - Accepts CRAM v3.1 (`CRAM\x03\x01`) alongside CRAM v3.0 (`CRAM\x03\x00`), with unsigned LEB128
    varints (`read_var_u32`) and all 4 new GA4GH CRAM v3.1 / `htscodecs` block compression methods:
    - **Method 5 — rANS Nx16** (`rans_nx16_decompress`): 4-way (`N=4`) and 32-way (`N=32`,
      `RANS_ORDER_X32`) 16-bit renormalised rANS decoder (`RANS16_L = 1 << 15`, little-endian
      `u16` refill) supporting order-0 (`TOTFREQ = 4096`), order-1 (raw and O0-compressed
      alphabet/zero-RLE frequency tables with configurable 1..12-bit shift), `STRIPE` (recursive
      N-way byte transpose), `PACK` (1/2/4-bit LSB-first packing + 1-symbol constant), `RLE` (both
      raw and O0-compressed metadata), `CAT` (raw pass-through), and `NOSZ` (caller-supplied size).
    - **Method 6 — Adaptive Arithmetic Coder** (`arith_decompress`): Subbotin 32-bit carryless range
      decoder (`RC_TOP = 1 << 24`, `RC_BOT = 1 << 16`) with adaptive move-to-front `SimpleModel`,
      supporting order-0, order-1, `EXT` (external bzip2 / rANS Nx16 fallback), `STRIPE`, `PACK`,
      `RLE` (raw & arithmetic-compressed meta), `CAT`, and `NOSZ`.
    - **Method 7 — FQZcomp v5** (`fqzcomp_decompress`): quality score compressor supporting
      `GFLAG_MULTI_PARAM`, `GFLAG_HAVE_SFLAG`, `GFLAG_DO_REV`, `PFLAG_HAVE_QMAP`, `PFLAG_HAVE_QTAB`,
      `PFLAG_HAVE_PTAB`, `PFLAG_HAVE_DTAB` (with 2-identical-byte RLE table reader), `PFLAG_DO_DEDUP`,
      `PFLAG_DO_LEN`, `PFLAG_DO_SEL`, `PFLAG_DO_POS`, and `PFLAG_DO_DELTA` over lazily-allocated
      16-bit context `SimpleModel`s.
    - **Method 8 — Name Tokeniser `tok3`** (`tok3_decompress`): multi-column read name decoder
      supporting all 12 token types (`TYPE_STRING`, `TYPE_ALPHA`, `TYPE_CHAR`, `TYPE_DIGITS0` +
      `TOK_DZLEN`, `TYPE_DIGITS`, `TYPE_DDELTA`, `TYPE_DDELTA0`, `TYPE_MATCH`, `TYPE_NOP`,
      `TYPE_END`, `TYPE_DUP`, `TYPE_DIFF`) and stream deduplication aliasing (`0x80`) over both
      rANS Nx16 and Arithmetic sub-streams.
  - **Independent verification** (`native/.work/final_bio/mk_cram31.py`, Python stdlib only):
    - `codec_edges.json`: 12 boundary payloads (`""`, `"\x00"`, `"\xff"`, lengths 3/31/33 for
      32-way edges, all 256 bytes ×2, 4-sym DNA, 2-sym binary, 1-sym constant, long RLE runs,
      structured 4-byte integers) × 21 Method 5/6 flag combinations + standalone FQZcomp & tok3
      (both rANS and Arithmetic) — 100% byte-exact match.
    - `cram31_all_codecs.cram` (3,609 B) + `ref31.fa`: 8 reads across 2 containers exercising all
      4 new codecs (`rans_nx16`, `arith`, `fqzcomp`, `tok3`) and all flags/token types — 100%
      field-for-field match against `expect_cram31.json`; `bio::summarize` reports version `3.1`.
- **`.crai` indexed CRAM slice-level streaming (`core/src/bio_cram.rs`, `core/src/bio_index.rs`, `views/bio_genome.rs`, `views/bio.rs`)**:
  - Implemented `read_crai` (gzip or plain 6-column TSV), `write_crai` (gzipped), and streaming
    `build_crai_from_file` (scans container headers and `MAPPED_SLICE` headers only, seeking over
    all `CORE_DATA` and `EXTERNAL_DATA` payloads without decompressing them).
  - Implemented `IndexedCram::open(path, fasta_refs)` (reads ONLY the SAM `FILE_HEADER` container
    on open when `.crai` exists; `slices_decoded == 0` on open) and `IndexedCram::fetch(chrom, beg,
    end, cap)` (groups overlapping slices by container, parses each container's `COMPRESSION_HEADER`
    once, seeks directly to `body_start + slice_offset`, and decodes only overlapping slices).
  - Wired `IndexedCram` into `Bio::open` (`indexed_kind` handles `.cram` + `.crai`) and `Genome`
    (windowed region fetch, automatic re-decode on late FASTA load via `icram.set_refs`, and
    `indexed.cram` / `indexed.slices_decoded` telemetry).
  - Verified on `multi_slice_v31.cram` (4 containers, 8 slices, 152 reads across `chr1` & `chr2`)
    + `.crai`: streaming-built `.crai` matches the Python-written `.crai` entry-for-entry, every
    query returns byte-exact records while decoding `0–1` of `8` slices (`slices_decoded < 8`).
- **CSIv1 index (`.csi`) for >512 Mb BAM and bgzip VCF/GFF/BED (`core/src/bio_index.rs`, `core/src/bio.rs`, `core/src/bio_bin.rs`, `views/bio_genome.rs`, `views/bio.rs`)**:
  - Implemented SAMv1/CSIv1 `reg2bin_csi`, `reg2bins_csi`, `csi_bin_limit`, `csi_depth_for_len`,
    `read_csi` (BGZF/gzip or raw `CSI\x01`), `write_csi` (BGZF-compressed), `csi_chunks` (ancestor
    `loffset` filtering + O(log B) binary search), `encode_csi_tabix_aux` / `decode_csi_tabix_aux`,
    and sparse `BTreeMap`-backed streaming CSI builder (O(populated windows) RAM even at gigabase
    coordinates).
  - Fixed BAM `l_ref` reads to unsigned `u32` (supporting up to 4 Gb contig lengths) and wired
    `.csi` auto-detection cleanly into `IndexedBam::open` (prefers `.csi` when `.bai` absent or
    any contig > 512 Mb, auto-building CSI for > 512 Mb BAMs without an index on disk) and
    `Tabix::open` (auto-loads `.csi` parsing Tabix `aux` metadata, auto-building CSI when headers
    or record coordinates exceed 512 Mb).
  - Polished Genome Browser ruler formatting (`fmt_ruler`) so zoomed-in windows at gigabase
    coordinates display distinct comma-grouped bp ticks (`1,500,000,600`, `1,500,000,800`, …)
    instead of repeating `1500.00 Mb`.
  - **Independent verification** (`native/.work/final_bio/mk_csi.py`, Python stdlib deflate level 6):
    `big_coord.bam` (58 BGZF blocks, 2 Gb `chrGiant` + 1.8 Gb `chrHuge`) + `.csi` (`min_shift=14,
    depth=6`), `big_coord.vcf.gz` (29 blocks) + `.csi` (Tabix aux), and `big_coord.bed.gz` (11
    blocks) + `.csi` (BED Tabix aux) — every query at **1.50 Gb, 1.65 Gb, and 1.95 Gb** recovers
    100% exact reads/variants/intervals while inflating only 1–5 BGZF blocks; streaming-rebuilt
    CSI matches on-disk `.csi` bin numbers, `loffset`s, and chunk starts identically.
- **Honest limits**:
  - `samtools`, `bcftools`, `tabix`, and `htscodecs` are not installed on this machine (and no
    downloads are permitted), so CRAM v3.1, `.crai`, and `.csi` interoperability is verified against
    independent spec-based Python stdlib writers (`mk_cram31.py`, `mk_csi.py`) rather than live
    `samtools` / `tabix` binaries.
  - CRAM external reference MD5 network fetch remains offline-only by design; `IndexedCram`
    decodes local FASTA or embedded slice references (and gracefully fills `'N'` with a UI banner
    if no reference is open).
  - BAM record `pos` remains signed 32-bit `int32_t` per the SAMv1 BAM binary spec (max ~2.147 Gb
    in BAM; bgzip VCF/GFF/BED with CSI `depth >= 6` use 64-bit `i64` coordinates past 4 Gb).
  - Windows and Linux targets are cross-checked via `cargo check --release --target ...` (0 errors,
    0 warnings) rather than executed natively on Windows/Linux hosts.

