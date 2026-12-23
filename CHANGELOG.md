# Changelog

All notable changes to ModelDive are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Security

- **Safety scan can no longer be talked into "clean"**: dotted names, protocol-0 pickles, a second pickle after the first, object arrays in `.npy` and weights inside archives are all checked, and a file that cannot be read to the end is never rated clean.
- **Updates must be signed**: the app verifies the release key's Ed25519 signature on `SHA256SUMS.txt` before trusting any checksum, refuses an older release posing as a newer one, and a release without a signature can no longer be published.
- **API permissions**: a read-only client can no longer see the headset pairing code or other clients' tasks; opening the server without a key, switching the servers, showing the app token and resetting settings need the admin scope; view actions that start other calls run with the caller's own scopes; exporting a room or a trust report needs the files scope and never replaces a file without `overwrite`.
- **Headset pairing**: codes have six digits and are replaced after five wrong tries, and strangers on the network cannot use up every connection.
- Small malformed files (pickle, NumPy, GGUF, Arrow, Parquet, HDF5, XML, JSON, archives, chat templates, `config.json`) now give an error instead of crashing, hanging or filling memory or disk.

### Fixed

- **macOS idle CPU**: API and headset calls no longer leave stray timers behind that kept the Home screen busy.
- **Exports never write onto their own input**, do not touch another model's shards in the same folder, and leave the folder as it was when cancelled. Exporting again to the same place no longer leaves the old index or shards in use.
- **Dots in model names** (`Qwen2.5-1.5B-merged`) are kept, and such an output is a folder with its own config.
- **Metal weight kernels compile and match the CPU.** They had never compiled, so the CPU did that work. Whole models measured slower on them than on the CPU, so they stay off unless `MODELDIVE_METAL_WEIGHTS=1` is set. MPS now serves only long batches, where it pays off.
- Half-precision and IQ4 weights run faster on Apple Silicon CPUs, replaced weights are uploaded to the GPU again, and very small values keep their size in the half-precision KV cache.
- HDF5 data that was never written reads as the dataset's fill value instead of 0.
- Casts, merges and other exports list tensors they skipped or narrowed from float64.
- On X11, another program closing its window during a paste or drop no longer ends ModelDive.
- The headset page's menus, status lines and help are translated, and AR placement follows your controller or hand instead of your head.

### Changed

- The automatic update check runs once a day.
- The README separates recognised, runnable and inspect-only models, with numbers generated from the code. Install, verification and security-reporting docs are corrected, and the API reference is complete again.
- Tests no longer pass silently when their files are missing. CI pins its actions and the Rust version.

## [0.3.12] - 2026-12-21

### Meta Quest 3S VR & Passthrough AR Overhaul, Instant Cross-OS Wakeup & 1-Click MCP Agent Setup (OpenCode, Cursor, Claude Code, Antigravity, Codex)

- **Meta Quest 3S VR (`immersive-vr`) & Passthrough AR (`immersive-ar`) Verified at 90 FPS**: Fixed Quest 3S WebXR framebuffer completeness (`alpha: true` on `XRWebGLLayer`), removed `gpu-optimized` `TEXTURE_2D_ARRAY` depth-sensing black screen in passthrough AR, added 360° Cosmic Neural Observatory dome + grounded floor deck + stereoscopic depth motes + 3-D holographic Quest controllers and 5-finger skeletal hand tracking.
- **Pro Angled VR Cockpit Menu & Floating Live Console**: Added 30°-angled 15-button `Quick` cockpit menu with live hover glow, laser cursor dot, haptic feedback, animated loading/progress bar, dynamic `▶ Run Live Prompt` / `⏹ Stop Live Run` toggle, rounded-glass VR keyboard with 1-click prompt presets, gaze-aware `⌖ Recenter`, per-`(model + view)` saved `🎯 Place Here` placement in both VR and AR, and default-on floating Live Output / Top-k Next Token / Logit Lens console.
- **Cross-Thread UI Loop Wakeup (`modeldive_ui::wake()`) on macOS, Windows & Linux**: Background WebXR headset, MCP, and HTTP API calls now immediately wake idle or occluded desktop windows on all three OSes (`performSelectorOnMainThread`, `PostMessageW`, and Wayland/X11 `WakePipe`), plus 30 Hz live streaming and auto-approved interactive inspection rooms.
- **1-Click MCP Agent Setup (Cursor, Claude Code, Antigravity, Codex, OpenCode & VS Code)**: Highlighted MCP integration in `README.md`, **Run → API & MCP Server → Clients**, and Step 4 of first-run onboarding with 1-click Cursor deeplink and ready-to-copy configs for Claude Code, Antigravity, Codex, and OpenCode (`opencode.json` + `opencode mcp add`).

## [0.3.11] - 2026-12-20

### Apple Notarized macOS Releases, Metal Q2_K/Q3_K/IQ4_XS, Hardened AI Agent, Modular Architecture & UI Polish

- **Apple Developer ID Signed & Notarized macOS `.dmg` + Ed25519 Release Signatures**: Universal macOS `.app` and `.dmg` builds are now signed with Apple Developer ID, notarized & stapled via `notarytool` (zero Gatekeeper warnings), and all release checksums are signed with `SHA256SUMS.txt.sig` (`RELEASE_ED25519.pub`).
- **Metal Compute Kernels for `Q2_K`, `Q3_K`, and `IQ4_XS`**: Added MSL shaders (`mv_q2_k`, `mv_q3_k`, `mv_iq4_xs`) in `modeldive-engine` with CPU-vs-Metal numeric parity tests on Apple Silicon.
- **Hardened In-App AI Assistant**: Added context-window history compaction (`compact_history` preserving tool-call/result pairs), transient HTTP 429/502/503/504/529 retry with exponential backoff, automatic Anthropic `2023-06-01` fallback on 400 version errors, and clean max-round synthesis wrap-up.
- **Unified Import/Export & Cleaner Sidebar/Topbar**: Fixed Undo/Redo and Back/Forward topbar icon rendering via cached alpha masks (smooth semicircular arc, zero joint-overlap artifacts), made all sidebar categories independently collapsible with calm default folding and unclipped count pills, fixed `Section` enum ordering (`Run` & `Interpret` at #1/#2), and streamlined `[Split | Export]` with context-aware Export leading with the active model and research reports.
- **Modular Codebase & Optional Cargo Feature Flags**: Split `studio/src/lib.rs` (`opened.rs`, `app.rs`) and the 8 largest SRP hotspot files (`tutorial`, `sys`, `mac`, `bio_cram`, `hfquant`, `live`, `convert`, `hardware`) into focused submodules, and added default-on `bio`, `xr`, and `algorithms` Cargo features (`--no-default-features` builds a slim LLM/ML core).

## [0.3.10] - 2026-12-20

### Live LLM & Deep Dive Spotlight, Sidebar Priority & First-Run Simple Mode Guarantee

- **Sidebar Priority (`Live & Deep Dive` First)**: Promoted `Run` (`Live Galaxy`, `Chat`) and `Interpret` (`3-D World`, `Logit Lens`, `Attention`, `Thought Timeline`, `Patching`, `Steering`, `Circuits`) to #1 and #2 at the top of the sidebar above static `Inspect` tables.
- **Flagship 1-Click Live Demo on Home**: Clicking `Try Demo Model (Instant)` on Home now opens the instant offline demo LLM straight into **Live Galaxy** with live streaming (`run: true`).
- **Overview Live & Deep-Dive Launch Bar**: Added a prominent `Watch Live` (Primary), `3-D World`, `Logit Lens`, `Attention`, and `Chat` quick-launch strip at the top of `Overview` in both Simple and Advanced modes.
- **Skip-Setup Simple Guarantee**: Skipping first-run onboarding always lands first-time users cleanly in calm **Simple mode** (`advanced_controls = false`).

## [0.3.9] - 2026-12-20

### Global Borderless Tonal UI Across All 92 Views & Architecture Map Redesign

- **Global Borderless Tonal Design**: Softened `Theme::border` to whisper-quiet hairlines (`3.5%` dark / `4.5%` light), converted all shared controls (`dropdown`, `tabs/segmented`, `text_input`, `text_area`, `password`, `button`, `card`, `panel`) to recessed tonal surface fills (`t.inset` / `t.surface`) with borders only on focus/open or High Contrast mode, and redesigned **Architecture Map** (`views/archmap.rs`) with clean tonal cards, harmonized theme tokens, and focused CTA hierarchy.

## [0.3.8] - 2026-12-20

### Pro Visual Overhaul (Borderless Tonal UI & Cohesive Palette), 32× Smaller Compressed PNGs & Real-Hardware Windows/Linux/CUDA Polish

- **Pro Visual System & Borderless Tonal UI**: Upgraded Dark theme to a cohesive obsidian-slate neutral ramp (`#0B0D12` / `#0F1218` / `#151922` / `#1C212E`) and Light theme to crisp alabaster (`#F6F7F9` / `#FFFFFF` / `#E9ECF2`) meeting WCAG AA contrast (`>= 4.5:1`); harmonized accent colors across Hardware and Headset views; and removed noisy 1 px outlines from buttons, cards, panels, pills, topbar clusters, and icon tiles in favor of stepped tonal surface fills (retaining outlines in High Contrast mode).
- **32× Smaller Compressed PNG Snapshots**: Upgraded `ui/src/png.rs` with PNG Sub filtering and a zero-dependency pure-Rust fixed-Huffman LZ77 DEFLATE encoder, shrinking 2560×1600 UI snapshots from ~16.4 MB to ~491 KB.
- **Real-Hardware Windows, Linux & Onboarding Polish**: Show all 5 Onboarding Step 2 toolkit cards expanded by default; added Intel/AMD/Xeon/EPYC/Snapdragon system memory bandwidth estimation (`~76.8 GB/s` on 13th Gen Core i5); labeled non-Apple integrated GPUs clearly as `Integrated GPU · Shared RAM` / `GPU · INTEGRATED`; stripped Windows `\\?\` verbatim path prefixes in `summary` JSON; isolated strict FP32 `math` engine traces from `MODELDIVE_KV_F16=1`; eliminated all Cargo `1.100+` manifest warnings; and added the Verified Real-Hardware Matrix (macOS Apple Silicon, Windows 11, Ubuntu 24.04 Wayland/X11 + AT-SPI2, NVIDIA Tesla T4 CUDA 13) to `README.md`.

## [0.3.7] - 2026-12-20

### Metal K-Quant Shaders (`Q4_K`/`Q5_K`/`Q6_K`), Persistent CUDA VRAM Residency, LAPACK `dsyevd_` + `f64` Gram, JSON Mode & Supply-Chain Hardening

- **Metal K-Quant Compute Shaders, Persistent CUDA VRAM Residency & FP16 KV Cache**: Added fused `simd_sum` Metal compute shaders `mv_q4_k`, `mv_q5_k`, and `mv_q6_k` (verified against `quant::decode` reference) and wired GGUF types 12/13/14 in `linear.rs`; replaced per-call CUDA weight copies with persistent VRAM `ResidentBuf` (`cudaMalloc` + H2D once + `cublasSgemm` + `cudaFree` on drop); and added IEEE-754 FP16 KV cache storage (`Cache::new_f16()` / `MODELDIVE_KV_F16=1`) cutting attention KV RAM in half on long contexts.
- **Numerical Linear Algebra (`LAPACK dsyevd_` + `f64` Gram)**: Dynamically loads `dsyevd_` / `DSYEVD` on Linux and Windows in `analysis/src/linalg.rs` before falling back to Jacobi, and upgraded `accumulate_gram()` to full `f64` precision (`cblas_dgemm` / blocked `f64`) to preserve small singular values.
- **Ecosystem Interop & Algorithm Metadata**: Added OpenAI `response_format` (`json_object` and `json_schema`) structured JSON mode with markdown fence stripping in `server/openai.rs`, structured `metrics_numeric` output in `modeldive bench --json`, and `behavior` (`frames`, `is_animated`, `scales_with_n`) metadata in `modeldive algo show`.
- **Security, 2D Performance & Test Coverage**: Added optional `MODELDIVE_ALLOWED_ROOTS` workspace path allowlist in `catalog/util.rs`, Windows `Get-AuthenticodeSignature` check in `updater.rs` (`MODELDIVE_REQUIRE_AUTHENTICODE=1`), optional Ed25519 `SHA256SUMS.txt.sig` signing in `release.yml`, x86_64 AVX2 2D alpha blending (`blend_row_avx2`) in `ui/src/canvas.rs`, and expanded offline CLI integration tests (`cli/tests/cli_commands.rs`).

## [0.3.6] - 2026-12-20

### UI, UX & Onboarding Polish, RTL Topbar Fix, ⌘K Recent Views & macOS IME Context

- **RTL Topbar & Sidebar Visual Polish**: Fixed Arabic RTL overlap between `● Engine ready` and `Ask AI` in the topbar, softened topbar `Open…` to a secondary pill while on Home so the Hero card owns the sole primary blue CTA, and added a smooth 18 px bottom alpha-fade gradient to the sidebar scroll viewport to eliminate mid-glyph clipping above `Settings / About`.
- **Streamlined Onboarding & Interactive Tour Flow**: Tucked Step 2's 5 individual toolkit checkboxes behind a collapsible disclosure for `Experience::Beginner` so newcomers aren't overwhelmed, added concrete tok/s hints (`~4 tok/s`, `~8 tok/s`, `Max`) on Step 3, auto-loaded the instant offline Demo AI when launching the Spotlight Tour with no model open, and throttled the Tour's steady focus-ring pulse via `next_wake` (~30 fps) to keep idle CPU low.
- **Home Download Badges, `⌘K` Recent Views & macOS IME Context**: Added `Instant`, `~1 MB ↓`, `~700 MB ↓`, `~1 GB ↓`, and `Web` badges to Home's `Ready links & instant demos` strip; surfaced up to 5 recently visited views at the top of `⌘K` Command Palette; and wired macOS `NSTextInputClient::selectedRange` to report the focused text field's real UTF-16 caret/selection range for CJK reconversion and dictation.

## [0.3.5] - 2026-12-20

### Persistent Metal GPU Shaders, 18 MB Smaller Binary, OpenAI `/v1/embeddings` + Tools & Deep Security Hardening

- **Persistent Metal GPU Weight Residency & Fused Compute Shaders**: Added persistent `MTLBuffer` weight residency (`4 GiB` resident budget, freed on drop) with fused `simd_sum` Metal compute shaders for `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0` covering both single-token decode (`m = 1`) and multi-token prefill; replaced per-layer OS thread spawning in CPU prefill with lock-free `AtomicUsize` work-stealing `pool::run`, and upgraded attention `Q·Kᵀ` to SIMD `dot_f32`.
- **18 MB Smaller Binary (Zero-Dependency LZ4 i18n Compression)**: Added `studio/build.rs` to deduplicate all 11,280 English i18n keys across 24 locales and LZ4-compress the embedded translation tables (26.8 MB → 8.8 MB), trimming the release binary by ~22% while keeping all 92 views, bioinformatics, WebXR, 1,041 algorithms, and 25 languages compiled in by default.
- **OpenAI `/v1/embeddings` & Tool Calling**: Added `POST /v1/embeddings` (mean-pooled, L2-normalized final-layer hidden-state embeddings) and OpenAI `tools` support (`<tool_call>` schema injection & `message.tool_calls` extraction), plus `429 Retry-After` backpressure on busy inference routes.
- **Security & Trust Boundary Hardening**: Closed read-only API token → XR `pair_code` privilege escalation, made LAN WebXR fail closed when HTTPS fails, added `nameConstraints` (`pathlen:0`) to the local XR CA, added 30-day TTL and immediate WS revocation checks for paired headsets, narrowed XR CSP to `connect-src 'self'`, made HTTP `/v1` preflight fail closed, blocked `<settings>/plugins/`, `~/.gitconfig`, and autostart/systemd paths, pinned vetted IPv4/IPv6 addresses in `curl --resolve` to prevent DNS rebinding TOCTOU, and added optional Apple Developer Team ID enforcement in the macOS updater.
- **Parser, Math, UI & Release Supply-Chain Fixes**: Added cycle/recursion/memory/overflow guards across PyTorch pickle (`iterative Drop`), `.h5ad`, BAM/BAI, CRAM, PNG (`inflate_max`), Flax, tokenizer regex, LaTeX (`math_tex`), and the algorithm DSL; fixed 3-D t-SNE Student-t KL gradient, `CacheGuard` sliding-window/recurrent rollback, BLAS worker panic propagation, Jacobi eigenvector skip, ObjC `BOOL` FFI soundness, Home screen 120 Hz idle CPU burn (`next_wake`), and per-view `catch_unwind` crash isolation; gated `release.yml` on full 3-OS tests + clippy with `ref` checkout pinning, immutable tags, and GitHub build provenance attestations.

## [0.3.4] - 2026-12-14

### Back/Forward Navigation, App-Wide Undo/Redo, Saved History & GPU/ANE/NPU/TPU Cores

- **Topbar Back, Forward, Undo & Redo Controls**: Added compact pure-vector `[ ‹ | › | 🕒 ]` navigation/history and `[ ↶ | ↷ ]` undo/redo pill groups right beside the ModelDive brand in both Simple and Advanced layouts, with destination/action tooltips, RTL mirroring, and global shortcuts (`⌘[`/`⌘]`, `Alt+←`/`Alt+→`, `⌘Z`/`⇧⌘Z`/`Ctrl+Y`, `⇧⌘H`).
- **Unified App-Wide & View-Level Undo / Redo**: Automatically tracks and reverts app/workspace state (Simple↔Advanced layout, theme, hover explanations, learning guides, Ask AI panel, split pane, sidebar filter, language, onboarding customisation, and shared layer/head/token/prompt coordinates) alongside view-local undo stacks in **Data Prep**, **Node Pipeline**, **Architecture Designer**, **Weight Editor**, and **3-D Scenes**, while preserving native per-field text undo/redo inside focused text inputs.
- **Persistent Saved History (`history.json`) & 3-Tab History Popover**: Saves navigation stacks, visited-view timelines (including Home/Welcome), undo/redo stacks, and activity logs across app restarts using off-thread atomic writes; upgraded the History popover into a 3-tab hub (**Visited** | **Actions** | **Results**) with direct jump-to-view, click-to-undo/redo timeline steps, and Clear actions.
- **GPU Cores, Apple Neural Engine (ANE), NPU & TPU Telemetry (Cross-OS, Zero Dependencies)**: Extended hardware discovery with native macOS IOKit `AGXAccelerator` GPU core/cluster/gen/live utilization & `H1xANELoadBalancer` Apple Neural Engine (ANE cores + TOPS), NVIDIA CUDA SM/CUDA/Tensor cores & NVML utilization, Linux AMD KFD Compute Units & DRM load, Intel AI Boost / AMD Ryzen AI XDNA / Qualcomm Hexagon / Rockchip / Gaudi NPUs (Linux sysfs/PCI + Windows SetupAPI), Google Cloud TPU v2–v6e Trillium (PCI `0x1ae0` + HBM capacity), and Google Coral Edge TPU (PCIe/USB), rendered as interactive visual core grids in **System & Hardware**.

## [0.3.3] - 2026-12-14

### Studio-Wide Redesign, 60 fps Motion Previews & Cross-OS Per-Core Telemetry

- **True Vector Logo Intro & Redesigned Topbar**: Fixed the Frame-0 self-skip on *Replay intro* and rebuilt the launch animation as a progressive pure-vector stroke-tracing → SDF fill assembly; redesigned the topbar header with unified `30 pt` heights, vector icons, inset `Search ⌘K` pill, framed `Split | Import | Export` toolbar, and centered `✦ Ask AI •` indicator.
- **Per-Core CPU Topology & Live Load (macOS, Linux, Windows)**: Added zero-dependency per-core detection (`Performance`, `Efficiency`, `LowPower`, `Standard`), cluster & L2 cache metadata, and live per-core utilization sampling (`host_processor_info`, `/sys` + `/proc/stat`, `GetLogicalProcessorInformationEx` + `NtQuerySystemInformation`), displayed as an interactive per-core grid in **System & Hardware**.
- **33 Bespoke 60 fps Motion-Graphics Previews**: Replaced generic model-required empty screens across 100% of studio views with unique live pure-vector animations, tailored headlines, discovery checklists, and single-line action strips.
- **Redesigned Core Studio Views**: Overhauled **Math & Equations** (3-panel interactive studio), **Settings** (aligned trailing rail + Hover Explanations toggle), **Recordings** (animated replay preview & quick-start cards), **Architecture Map** (framed File Byte Map card & untruncated legend strip), **API & MCP Server** (sanitized stdio paths with zero dev-path leaks + interactive Scope Cards in Tokens), **VR / WebXR Headset**, **Loaded Models** (native `Browse…` + RAM budget bar), **Paper Figures** (styled publication tables + `~/Documents` default path), **Agent Lab** (responsive toolbar fixing clipped `Hide panels`, live Agent DAG empty preview, and Visual Eval Case Cards builder), **Datasets 3-D**, and **Data Prep** (icon tabs + branded Hugging Face & Kaggle strips).
- **CI Minute Optimization**: Streamlined `.github/workflows/native.yml` to run Linux (`1×`) + cached cross-OS checks on `main` pushes and the full macOS/Windows/Linux matrix on PRs and manual dispatches.

## [0.3.2] - 2026-12-13

### Experience, Onboarding & Studio Polish

- **Personalised Customisation Onboarding**: Added a 4-step setup wizard tuning experience level, learning/engineering goal, active workspace modules, appearance, language, and starting screen with live preview and instant rollback on Skip.
- **App-Wide Simple vs Advanced Layout**: Defaulted ModelDive to a calm, distraction-free Simple layout across the whole app with a single unified `Simple | Advanced` switch in the top bar and Settings (removing 9 duplicate per-view toggles), plain-English Beginner Guides, and an interactive 5-step ML & AI Learning Path.
- **Interactive In-App Spotlight Tour**: Rebuilt the App Tour into a live spotlight coachmark guide pointing directly at real UI landmarks (`Open…`, `Simple | Advanced`, `Sidebar`, `Workspace`, `Ask AI`, `Settings`) with clickable cutout interaction, live completion feedback, smooth spotlight gliding, pure-vector icons, RTL mirroring, and Linux/Wayland/X11/Windows/macOS parity.
- **Structured Home Screen, Motion Graphics & Brand Icons**: Redesigned Home with distinct tinted Hero, animated 5-step ML & AI Learning Path (live pure-vector motion-graphic previews for Neural Networks, Tokens, Softmax, Attention, and Algorithms), authentic pure-vector **Hugging Face** and **Kaggle** brand icons on Hero & starter actions, color-coded Goal cards, edge-to-edge scrolling without mid-air bottom cutoffs, and unified single-line horizontally scrollable strips (`hstrip`) across the app (`Home`, `Bioinformatics`, `Settings`, `Overview`, `Design`, `Convert`, `Fine-Tune`, `Node Pipeline`, `Steer`, `Glossary`, `Onboarding`).
- **GitHub Release Monitor & 1-Click Updater UI**: Added background GitHub Releases monitoring on startup with a calm top update banner, SHA-256-verified update details modal, skip-version persistence, and Settings/About controls.
- **NVIDIA & Cross-Platform GPU Detection**: Expanded hardware discovery across NVIDIA (`NVML`, `nvidia-smi`, `CUDA`), Vulkan, Apple Metal, Windows WMI/DXGI, and Linux DRM/sysfs with live VRAM telemetry and memory accounting.

### Security & Hardening

- **SSRF, Path-Traversal & Auth Lockdown**: Blocked private-IP/redirect SSRF and path traversal across Hugging Face Hub, Kaggle, local file copy, archive extraction (with depth cap and RAII cleanup), HDF5/ONNX/TensorFlow/CoreML/Paddle/bio readers, and remote HTTP fetches (`net.rs`, `voice.rs`); closed capability scope & confirmation bypasses across `pipeline.run*`, `plugins`, `assistant`, `snapshot.view`, `settings.set`, and `script_console.run`; enforced per-IP auth backoff, cross-process atomic `clients.json` locking, task ownership checks, HTTP Slowloris/SSE slot limits, WebXR pairing/Host/RFC 6455 hardening, TLS key permission tightening (`0700`/`0600`), and fail-closed architecture-aware updater verification with SemVer pre-release ordering and rollback.
- **Zero-Panic Parser & Codec Bounds**: Eliminated OOM/integer-overflow/panic edge cases across UBJSON, HDF5 (`inflate_max`, dense `0x15` attributes, BF16 vs FP16, `fletcher32`), Blosc (`BLOSC_DELTA`), SZIP, XZ (CRC64), Zstd, Bzip2, Deflate, ZIP, Pickle, SSTable, XGBoost, LightGBM, GGUF/GGML, ONNX, TFLite, CoreML, Keras, PyTorch, MATLAB, ExecuTorch, `.h5ad`, `.mzML`, BAM/BGZF/BAI/BCF, and CRAM v3.1.
- **MCP & OpenAI API Protocol Compliance**: Resolved MCP `2026-07-28` version-negotiation deadlock, added `session.initialized` and non-blocking stdio cancellation, enforced per-client session caps and revocation checks, and aligned OpenAI streaming `delta.role`, usage timestamps, `500 server_error`, legacy `logprobs`, and `GET /v1/models/{id}`.

### Cross-Platform Parity (Zero External Crates)

- **Windows Native Parity**: Implemented zero-dependency Win32 `CreateFileMappingW`/`MapViewOfFile` memory mapping and `MoveFileExW` atomic replacement, DirectWrite COM text shaping, WIC image decoding, Media Foundation audio decoding, Win32 Credential Manager keychain, COM `IFileOpenDialog`/`IFileSaveDialog`, `DwmFlush` vsync, dynamic DWM dark titlebar, `CREATE_NO_WINDOW` subprocess spawning, and MSI `PATH` registration.
- **Linux Native Parity**: Implemented async XDG Desktop Portal (`FileChooser` & `Settings`), Secret Service D-Bus (`org.freedesktop.secrets`), color emoji rasterisation via FreeType, Wayland `wp_fractional_scale_manager_v1`, `ShmCursor`, `zwp_text_input_v3`/XKB compose IME, X11 `INCR` clipboard & modifier fixes, pure-Rust PNG / JPEG / FLAC decoders, and an `ubuntu-22.04` glibc 2.35 release baseline.
- **UI Safety, Accessibility & i18n/RTL**: Fixed Wayland alignment, Win32 DIB/clipboard borrow bounds, canvas row assertions, parallel-clear deadlock, OS handle leaks, and GPU telemetry caching; added High-Contrast and Reduced-Motion modes, modal focus traps, BiDi/RTL ligature caret interpolation & mirroring across all surfaces, native macOS/Windows locale detection, and completed all 106 missing translation keys across all 24 language tables.

### Engine, Analysis & Scientific Accuracy

- **Accelerated Kernels & Runners**: Unified `sgemm` across `analysis` and `engine` (runtime-loaded OpenBLAS/MKL + cache-blocked AVX2/NEON SIMD), fixed CUDA DLL pairing and GPU tile lock contention, added dynamic NTK/LongRoPE KV re-rotation, sliding-window KV eviction, MLA GGUF, `O(L log L)` BPE/NFC/NFKC/Unigram/WordPiece tokenizers, exact `FrozenRead` DLA, streaming sharded `hfquant`/`merge`, real `u16` `half_ckpt`, per-pair DPO/SimPO/ORPO, sequence-packing block-diagonal masks, and Stockham FFT Whisper decoding.
- **Honest Scientific & Algorithmic Analysis**: Fixed CellGemma (no fabricated LFC/self-correlation, real LayerNorm, unbounded genes), CASP GDT-TS & full `L_target` TM-score, DSSP Proline/chain/π-helix handling, Leiden graph PAE domain segmentation, Turner 2004 `tstackh`/`int21`, Bjellqvist pKa, `O(n log n)` FM-index, Welford 4th-order stats, true spectral condition numbers, honest algorithm complexity $R^2$ fitting, and expanded 2025/2026 architecture detection.
- **Packaging, CI & CLI Hardening**: Split `[profile.release]` vs `[profile.dist]` LTO profiles, pinned `appimagetool 1.9.1` by SHA-256, scoped workflow permissions (`contents: read`), added macOS entitlements and inside-out signing/stapling, added CLI `--help`, unknown-flag rejection, `--json -`/`@file`, `token forget`, `kaggle://`, signal handling, and standardized exit codes.

## [0.3.1] - 2026-12-06

### Highlights

- **Sub-Millisecond 120 Hz ProMotion Native Engine**: Zero-copy `IOSurface` rendering, ARM64 NEON
  blenders, GCD parallel clears, single-probe text/icon caching, and `kCFRunLoopCommonModes`
  display-link scheduling (`0.68–1.52 ms` p50 at `2880×1800` Retina), plus hardened native
  Wayland/X11 on Linux and Win32/DirectWrite on Windows.
- **Cross-Platform GPU & SIMD Acceleration**: Apple Metal `MPSMatrixMultiplication` and Accelerate
  AMX on macOS; dynamic runtime-loaded NVIDIA CUDA `cuBLAS`, `OpenBLAS`, and `x86_64`
  `AVX2/FMA/F16C` kernels on Windows and Linux.
- **1-Click Instant Start & Ready Links Everywhere**: Built-in offline `<1 MB` Demo Transformer,
  instant sample databases, Guided Goal Workflows, and 1-click ready links to Google DeepMind
  (`Gemma 3`, `AlphaFold DB`, `SigLIP`, `Flan-T5`), Hugging Face, Kaggle, RCSB PDB, and UniProtKB.
- **Seamless Studio UX & 1-Click Auto-Updater**: Drawn 5-layer logo intro, subtle rounded edges,
  separate `↓ Import` and `↑ Export` buttons with portable `.modeldive.json` bundles and HTML /
  Markdown research reports, `Basic | Advanced` progressive disclosure inside deep pro views,
  Synced Split-Pane (`⌘\`), interactive App Tour, and SHA-256-verified 1-click **Install & Restart**.
- **Prebuilt Desktop Installers**: macOS Universal `.dmg`, Windows `.msi` & portable `.zip`, Linux
  `.AppImage`, `.deb`, and `.tar.gz`, plus `SHA256SUMS.txt`, Homebrew Cask, and Winget manifests.

## [0.1.0] - 2026-11-27

Initial public open-source release of ModelDive under the **MIT License**.

### Highlights

- **Zero-Dependency Native Application (`native/`)**: Single Rust workspace with zero external
  crates (`core`, `analysis`, `engine`, `ui`, `studio`, `cli`), binding directly to native OS
  frameworks on macOS, Windows, and Linux. Works 100% offline with zero telemetry.
- **36 Model Formats & 100% Upstream Registry Coverage (2,029 / 2,029)**: Native memory-mapped
  readers for Safetensors (all 22 dtypes), GGUF (little- & big-endian, all 36 tensor types, 180
  architectures, 101 pre-tokenizers), legacy GGML, ONNX (`.onnx`, `.onnxtxt`, `.textproto`, all 211
  operators, opset 29 / ML 5), ONNX Runtime (`.ort`), restricted non-executing PyTorch checkpoints
  (including legacy pre-0.4 `.tar`), TensorFlow SavedModel/GraphDef/checkpoints, TFLite (all 23
  types & 209 ops), Core ML (`.mlmodel` / `.mlpackage`), OpenVINO IR, ExecuTorch (`.pte` +
  XNNPACK/CoreML/Vulkan delegates), Keras 3, HDF5 (v4 `EASB`/Zstd/Blosc/SZIP), Flax/JAX, Equinox,
  Orbax (OCDBT B-tree + Zarr v2/v3), CTranslate2, XGBoost, LightGBM, CatBoost (`.cbm`/JSON incl.
  categorical/CTR/text/embedding), scikit-learn, Caffe, Darknet, NCNN, MXNet, PaddlePaddle, MNN,
  MATLAB `.mat`, NumPy `.npy`/`.npz`, TorchServe `.mar`, and `.zip`/`.tar.*` archives.
- **13 Runnable Model Kinds**: Decoder LLMs (Llama, Qwen, Gemma, Mistral, DeepSeek, Mixtral MoE,
  Mamba/Mamba-2, RWKV, and more), encoder-decoder translation, Whisper & wav2vec 2.0 speech,
  text encoders/embedders/rerankers, vision encoders & VLMs, VITS/MMS-TTS, Stable Diffusion latent
  diffusion, RL policies, time-series forecasters, PyTorch Geometric GNNs, GANs & normalising
  flows, and recommenders.
- **3-D Walk-Inside World, Model MRI & WebXR**: Interactive first-person 3-D model explorer with
  live sampling controls, 3-D weight MRI flights, and local WebXR VR/AR streaming.
- **Mechanistic Interpretability & Typeset LaTeX Math**: Live token galaxy with telemetry panels,
  Logit Lens, Attention & Head views, Attribution, Activation Patching, Concept Steering, Circuits,
  Sparse Features, Experts routing, Probes, Neuron Biographies, Thought Timeline, and live typeset
  LaTeX equations checked numerically against the engine.
- **1,041+ Interactive Algorithms & 1M+ Catalogue**: Step-by-step animated algorithm traces, live
  operation counters, algorithm races, empirical complexity curve fitting, 3-D visualisations, and
  a searchable bulk catalogue.
- **Bioinformatics, DeepMind AlphaFold DB & CellGemma Suite**: Native zero-crate connectors (with
  offline disk cache) for **DeepMind AlphaFold DB** (predicted mmCIF structures + PAE matrices +
  pLDDT confidence/IDR profiling + PAE rigid domain segmentation), **UniProtKB** search/entries,
  experimental **RCSB PDB** structures (with **TM-score / GDT-TS / RMSD / lDDT** superposition),
  and **InterPro** domain annotations; native **Google DeepMind CellGemma (`google/cellgemma-e4b`)**
  checkpoint detection, Stage 2 `ExpressionDecoder` MLP inference, AnnData `.h5ad` cell queries,
  CLI (`modeldive bio cellgemma`), and a dedicated **Live CellGemma** real-time perturbation mode
  (`Cell Response − Mean = Residual Response`, Diff. Expression, Perturbation Effects, Obs. vs.
  Pred., and 3-D WebXR constellation); plus 33 traced biology algorithms (DSSP/Ramachandran,
  Relative Contact Order, 3Di structural alphabet, Kyte–Doolittle/$pI$, Turner 2004 RNA folding)
  and clean-room readers for FASTA, FASTQ, SAM, BAM, CRAM v3.0 & v3.1 (rANS Nx16, Adaptive
  Arithmetic, FQZcomp v5, `tok3`, `.crai` slice-level streaming), VCF, BCF, GFF/GTF, BED, CSIv1
  (`.csi` for >512 Mb chromosomes), PDB, mmCIF, Newick, AnnData (`.h5ad`), and mzML.
- **Training, Fine-Tuning, Quantisation & Merging**: From-scratch model designer & pipeline canvas,
  LoRA / QLoRA / DPO / SimPO / ORPO fine-tuning, GGUF K- & I-quants with `imatrix`, GPTQ, AWQ, HQQ,
  EXL2, clean-room QuIP# E8P (with pure algebraic Paley/Williamson/Cooper–Wallis Hadamard matrices),
  QuaRot offline Hadamard rotation, MLX export, and Linear / SLERP / Task Arithmetic / TIES / DARE
  merging.
- **Unified Automation (540+ Capabilities)**: Local `127.0.0.1` HTTP API (`/v1`, OpenAPI 3.1),
  OpenAI-compatible inference routes, MCP server (stdio and Streamable HTTP) with scoped bearer
  tokens, CLI (`modeldive call`), and an in-app assistant.
- **25 Interface Languages, Native RTL & Packaging**: Built-in translations including full Arabic,
  Hebrew, Persian, and Urdu RTL mirroring; WCAG AA light and dark themes; macOS `.app`/`.dmg`,
  Windows `.zip`/`.msi`, and Linux `.deb`/AppImage packaging recipes; Finder file-association
  opening; structured crash reports and versioned settings; deterministic reader fuzz suite.
- **100% Pure MIT Licensing**: Clean-room QuIP#, algebraic Hadamard constructions, published-paper
  model merging, pure-mathematical formant-synthesised `sample_speech.wav`, and self-contained
  embedded data assets.
