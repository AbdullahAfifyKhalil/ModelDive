# Algorithms tab (6u) — research note, 2026-11-26

## Architecture & extensibility

Goal: "all known algorithms" reachable by growth without faking implementations.

- **Declarative registry** (`native/crates/analysis/src/algo.rs` + `algo_*.rs`): entries are data (`id`, `name`, `aliases`, `family`, `problem`, 3-level `about` [plain, how it works, expert], `time`, `worst`, `space`, `params`, `shape`, `kind`, `refs`, `related`, TeX `eq`, `imp`, `source`, `example`).
- **Four growth paths**:
  1. Native Rust modules (`algo_sort.rs`, `algo_graph.rs`, `algo_str.rs`, `algo_dp.rs`, `algo_geo.rs`, `algo_num.rs`, `algo_crypto.rs`, `algo_ds.rs`, `algo_ml.rs`, `algo_misc.rs`, `bio.rs`/`bio2.rs`/`bio3.rs`, plus round-two `algo_r2a.rs`–`algo_r2p.rs`).
  2. Step-language user/community JSON (`<settings>/algorithms/*.json`), parsed and example-checked before registration (`algo_dsl.rs`).
  3. Bulk catalogue files (`<settings>/algorithms/*.algocat`, tab-separated with optional 10th step-language column), indexed in compact arena + sorted prefix token table (`algo_catalog.rs`) for millions of catalogued entries.
  4. Honest status separation: catalogue entries without a step-language body are clearly marked `"catalogued, not runnable yet"` and never faked.

## Round one (2026-11-26)

- 522 listed, 492 implemented (including 33 bioinformatics entries from 6v and 5 step-language samples), 30 stubs marked not implemented.
- Known round-one approximations: Timsort without galloping; Shamos–Hoey status as a list (O(n²)); closest pair O(n log² n); DFA minimisation by Moore rounds; Raft/Paxos/2PC single-process toy simulations; Naive Bayes threshold 0.8 on a diagonal boundary.

## Round two (2026-11-26)

### 1. Coverage: 1,033 implemented, 0 stubs across 42 families

- **All 30 round-one stubs implemented, traced, and reference-checked**:
  - `algo_r2a.rs` (6): `block-sort`, `patience-sort`, `van-emde-boas`, `boyer-moore-galil`, `apostolico-giancarlo`, `ukkonen-suffix-tree`.
  - `algo_r2b.rs` (4): `fortune-voronoi`, `chan-convex-hull`, `ear-clipping`, `sutherland-hodgman`.
  - `algo_r2c.rs` (7): `strassen`, `qr-algorithm`, `svd-jacobi`, `conjugate-gradient`, `gmres`, `fft-bluestein`, `schonhage-strassen`.
  - `algo_r2d.rs` (10): `rsa-toy`, `ecdh-toy`, `ed25519-toy`, `lzma-toy`, `ldpc`, `turbo`, `barnes-hut`, `fluid-mac`, `cyk-parser`, `earley-parser`.
  - `bio.rs` aliases wired in `algo.rs` (3): `zuker` → `bio.zuker_turner`, `blast` → `bio.blast`, `bwa-mem` → `bio.seed_extend`.
- **All 4 round-one approximations upgraded with exact implementations** (`algo_r2e.rs`):
  - `timsort-galloping` (run detection, invariant stack merges, binary-search galloping trigger after `MIN_GALLOP = 7`).
  - `shamos-hoey-treap` (sweepline with balanced `BTreeSet` status ordered at current sweep x, O((n + k) log n)).
  - `closest-pair-nlogn` (presorted y-list linear partition + 7-neighbour strip check, O(n log n)).
  - `hopcroft-minimisation` (worklist splitting by smaller block, O(n log n)).
- **18 new families & deep domain expansion** (`algo_r2e.rs`–`algo_r2p.rs`):
  - Added families: `game search`, `satisfiability`, `constraint solving`, `planning`, `quantum`, `streaming and sketching`, `online algorithms`, `approximation`, `computer graphics`, `image processing`, `computational linguistics`, `databases`, `operating systems`, `networking`, `concurrency`, `computational finance`, `robotics`, `control`.
  - Grand total: **1,033 implemented / 1,033 listed (0 stubs)** across **42 families** and **10 3-D rooms** (`Array hall`: 252, `Table archive`: 147, `Point plane`: 129, `Curve studio`: 116, `Graph garden`: 88, `Bit panel room`: 87, `Grid maze`: 71, `Matrix vault`: 67, `String gallery`: 48, `Tree house`: 28).

### 2. Independent verification

Every single built-in algorithm is verified automatically in `cargo test --release -p modeldive-analysis algo` (38/38 passed, 0 warnings):
- `round_two_verified` runs every round-two entry across 5 generated inputs (`random`, `few unique`, `sorted`) and asserts `verified == true` and non-empty trace steps.
- `every_entry_runs_on_its_sample` executes all 1,033 entries on their sample input.
- `registry_is_consistent` checks uniqueness of IDs/aliases, valid families, valid `related` links, and parseable complexity curves `curve(&x.time, n)`.
- Cross-checks: `every_sort_sorts` (54 sorts on lengths 0..100), `searches_find_the_first_index` (all sorted searches on 60 cases), `pattern_searches_agree` (all pattern searchers incl. `colussi-search`, `two-way-search`, `suffix-array-search` vs naive on 180 cases), `hulls_agree_and_geometry_checks`, `spanning_trees_flows_matchings_agree`, `shortest_paths_agree`, `dynamic_programs_against_brute_force`, `ssa_matches_schoolbook`.
- Published test vectors: NIST/RFC vectors for SHA-256, SHA-1, MD5, HMAC, AES (FIPS-197), ChaCha20 (RFC 8439), Poly1305 (RFC 8439 §2.5.2), BLAKE2s (RFC 7693), SHA-3/Keccak-256 (FIPS 202), HKDF (RFC 5869), PBKDF2-HMAC-SHA256 (RFC 6070), SipHash-2-4, XXH32, PCG32 (O'Neill reference sequence), Golay [24,12,8] 3-error correction, Reed–Muller RM(1,4) FHT ML decoding, BCH(15,7,5), RS, Polar(16,8).
- Studio & CLI checks: `every_kind_draws_a_room` (builds 3-D `Scene` for all 1,033 entries with valid nodes/edges), `actions_audit` (`Algorithms` in `BOUND_VIEWS`), `catalog_guard` (every view action declared in `actions()` and consistent across CLI/API/MCP).

### 3. Bulk catalogue benchmark (1,000,000 entries)

Measured via `algo::catalog::tests::scale_1m_file` (real 117 MB `.algocat` file on disk, deleted after test) and `modeldive algo catalog-bench 1000000`:
- **Entries**: 1,000,000 (`117.3 MB` on disk, `1,000,042` distinct tokens)
- **Disk load + index**: `1.255 s` (`1.733 s` via `catalog-bench`)
- **In-memory footprint**: `227.6 MB` (single arena + `u32` postings + sorted prefix token array)
- **Search latency** (paging top 50):
  - `"zzz"` (0 hits): `0.79 µs`
  - `"quantum walk 77"` (44 hits): `0.20 ms`
  - `"cat 999999"` (1 exact hit): `0.74 ms`
  - `"greedy cut"` (3,956 hits): `0.86 ms`
  - `"parallel heap"` (3,887 hits): `2.43 ms`
  - `"sort"` (179,874 hits): `12.62 ms`
  - `"s"` (549,584 hits, worst 1-char prefix): `19.45 ms`

### 4. Honest limitations & approximations still remaining

- `block-sort` uses Kim–Kutzner SymMerge (O(n log² n) in-place stable merge, not full Huang–Langston O(n log n) internal-buffer block sort); noted in `about`.
- `fortune-voronoi` stores beach-line arcs in a `Vec` (O(n²) worst case rather than balanced-tree O(n log n)); noted in `about`.
- `timsort-galloping` always buffers the left run (rather than buffering the shorter of left/right).
- Distributed consensus entries (`raft`, `paxos`, `two-phase-commit`, `pbft`, `chandy-lamport`, `bully-election`, `chang-roberts`, `gossip-anti-entropy`) are deterministic single-process discrete-event simulations (not networked sockets).
- `rsa-toy`, `ecdh-toy`, `ed25519-toy`, `elgamal-toy`, `paillier-homomorphic`, `schnorr-signature`, `shamir-secret-sharing` operate on small/u64-scale parameters for educational tracing and must not be used for real security.
- Shared-file follow-ups noted for coordinator (not edited directly due to parallel-agent file ownership):
  - `views/math_tex.rs`: `\binom{n}{k}` and `\begin{cases}...\end{cases}` rendering fixes.
  - `studio/src/lib.rs`: add `"Algorithms"` to `no_model_view(...)` so the Algorithms tab opens without requiring an ML model to be loaded first.
  - `assets/lang/*.tsv`: merge staged 24-language translations from `native/.work/algo2/tr/merge_ready/`.
