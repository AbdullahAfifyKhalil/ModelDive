# ModelDive Architecture

ModelDive's native application is written in clean-room Rust with **zero external crates**
(`native/Cargo.lock` lists only the six workspace crates). Operating-system services
(windowing, GPU acceleration, text shaping, audio, and keychain) are reached directly through
native platform FFI.

## Workspace Crates

| Crate | Path | Responsibilities |
|---|---|---|
| `modeldive-core` | `native/crates/core` | Memory-mapped model readers (36 formats), bioinformatics readers (`FASTA`, `FASTQ`, `SAM`, `BAM`, `CRAM v3.1`, `VCF`, `BCF`, `PDB`, `mmCIF`, `h5ad`), AlphaFold DB / UniProtKB / RCSB PDB / InterPro connectors, datasets (`Parquet`, `Arrow`, `JSONL`, `CSV`), codecs (`DEFLATE`, `Zstd`, `LZ4`, `Snappy`, `bzip2`, `XZ`), JSON, and algebraic Hadamard / `E8P` math. |
| `modeldive-analysis` | `native/crates/analysis` | Streaming statistics, spectral/SVD analysis, linear algebra, PCA / t-SNE / UMAP projections, calibration & eval metrics, empirical complexity fitting, and 1,041+ traced interactive algorithms (including 33 structural & sequence bioinformatics algorithms). |
| `modeldive-engine` | `native/crates/engine` | Native neural execution across 13 model families (LLMs, Mamba/RWKV, CellGemma, Diffusion/Flux, VLMs, Speech/Audio, ViTs, GNNs, RL, Time-Series, GANs/Flows, Recommenders), GPU & SIMD compute (`Metal MPS` + `Accelerate AMX` on macOS; dynamic runtime `CUDA cuBLAS`, `OpenBLAS`, and `AVX2/FMA/F16C` on Windows & Linux), LoRA/QLoRA/DPO training, quantisation, merging, mechanistic interpretability hooks, and the built-in offline Demo Transformer. |
| `modeldive-ui` | `native/crates/ui` | Immediate-mode 120 Hz native UI renderer (zero-copy `IOSurface` + ARM64 NEON + GCD on macOS; `Win32`/`DirectWrite` on Windows; native `Wayland` + `X11` + `FreeType`/`HarfBuzz` on Linux), native LaTeX typesetter, 3-D viewport, WCAG AA light/dark themes, and full RTL layout mirroring. |
| `modeldive-studio` | `native/crates/studio` | 96 synchronized studio views on one shared clock, Focus Mode & `Simple | Advanced` progressive disclosure, Synced Split-Pane, separate Import/Export portable `.modeldive.json` bundles & interactive HTML/Markdown reports, local `127.0.0.1` HTTP / OpenAI API & MCP server, WebXR VR/AR headset server, 1-click SHA-256 auto-updater, and 25 interface languages. |
| `modeldive-cli` | `native/crates/cli` | Single self-contained native binary providing the desktop studio, JSON/CLI inspection, benchmarking, bioinformatics CLI, local OpenAI-compatible server, MCP server, and headless off-screen snapshots. |

## Studio Structure (`native/crates/studio/src/`)

```text
lib.rs          Studio root state, Ctx, lazily loaded model runners
catalog/        Typed capability catalog shared by HTTP API, MCP, CLI, and Ask AI
server/         Local HTTP server: OpenAI-compatible routes, /v1 capability API, MCP over HTTP
mcp/            Model Context Protocol (JSON-RPC 2.0), stdio/HTTP transport, resources, prompts
workspace.rs    Shared Workspace selection (layer, head, unit, token, tensor, prompt, dataset row)
notes.rs        Annotations (notes, highlights, pins) and saved workspace sessions
jobs.rs         Background job & streaming queue with cancellation and memory pre-checks
results.rs      Persistent benchmark & evaluation results store (results.jsonl)
components/     Shared UI components (tables, charts, math, pickers, info popovers, open-in menus)
shell/          Top bar, sidebar, status bar + GPU/Jobs popover, command palette, welcome, tour, updater
views/          One module per studio view implementing the View trait
xr/             Local WebXR VR/AR scene builder and headset WebSocket hub
```

## Key Design Patterns

- **Shared Workspace & Hand-Offs**: `ctx.ws` keeps the active layer, head, token, tensor, prompt, and dataset row synchronized across all 96 views and Synced Split-Pane (`⌘\`). Views jump to one another via `ctx.open_in(view, Target)`, pushing history entries navigable with `⌘[` / `⌘]`.
- **Non-Blocking Jobs & Streaming**: All heavy model loads, conversions, benchmarks, and inference streams run on background threads (`jobs::Job` / `jobs::Stream`) with cooperative cancellation (`modeldive_engine::stop::check()`) so the UI stays at 120 Hz.
- **Unified Capability Catalog**: Every studio view exposes typed `ActionSpec` definitions in `catalog/` so every interactive workflow is automatically callable from the desktop UI, `modeldive call`, HTTP `/v1`, MCP, and Ask AI.
- **Offline-First & Private**: Zero telemetry; all model inspection and execution runs locally. Aside from the optional GitHub Releases update check (toggleable in Settings), network traffic occurs only on explicit user actions (Hugging Face, Kaggle, AlphaFold DB, UniProtKB, RCSB PDB, InterPro, or an opt-in hosted assistant key stored in the OS credential store). Runtime OS networking/TLS uses macOS Secure Transport / `curl` / `openssl`, Linux `libssl` / `curl` / `openssl`, and Windows `curl.exe`.

## Extending ModelDive

- **Adding a format reader**: Implement a reader in `native/crates/core/src/readers/`, register it in `FORMATS`, add a malformed-input unit test, and run `python3 -I scripts/gen_readme_tables.py`.
- **Adding a model family or runner**: Register family detection in `native/crates/engine/src/family/` and implement forward/inspection hooks in `native/crates/engine/src/`.
- **Adding a studio view or action**: Implement `View` in `native/crates/studio/src/views/`, register actions via `ActionSpec`, support light/dark/RTL layout, and route visible text through `lang::tr`.
- **Changing the headset page**: plain JavaScript in `studio/src/xr/client/js/`, joined in the order of the file numbers; try it without a build. Map of the files: [`docs/headset.md`](../docs/headset.md).
- **Adding or refining a translation**: One file, `native/crates/studio/assets/lang/<code>.tsv`; `build.rs` finds it and no code lists the languages. A file in `<settings>/lang/` works without a build. The format is in `studio/src/lang/file.rs`, the guide for translators in [`docs/translating.md`](../docs/translating.md).
