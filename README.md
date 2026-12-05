<div align="center">

<img src="assets/banner.jpg" alt="ModelDive — Zero-Dependency AI & Biology Studio" width="100%" />

<br />

<img src="assets/logo.png" alt="ModelDive Logo" width="132" />

# ModelDive

**One native, zero-dependency Rust app to open, inspect, run, visualise in 3-D/VR, edit, quantise, benchmark, and teach every AI model family, algorithm, and bioinformatics format locally.**

**[afify.co/modeldive](https://afify.co/modeldive)** — interactive Live simulator (LLM Galaxy, CellGemma, 3-D/VR, AlphaFold DB), full capture gallery, 6-crate explorer, and the story behind ModelDive.

[![Afify](https://img.shields.io/badge/afify.co-ModelDive-17191c)](https://afify.co/modeldive)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero External Crates](https://img.shields.io/badge/Rust-Zero%20External%20Crates-orange.svg)](native/Cargo.lock)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20%C2%B7%20Windows%20%C2%B7%20Linux-lightgrey.svg)](#quick-start)

[![Model Formats](https://img.shields.io/badge/Formats-36%20Native%20(GGUF%20%C2%B7%20Safetensors%20%C2%B7%20ONNX%20%C2%B7%20PyTorch%20%C2%B7%20MLX)-2563eb.svg)](#every-format--model-family)
[![Upstream Coverage](https://img.shields.io/badge/Architectures-2%2C029%2F2%2C029%20Upstream-0891b2.svg)](#every-format--model-family)
[![LLM Families](https://img.shields.io/badge/LLMs-Llama%20%C2%B7%20Qwen%20%C2%B7%20Gemma%20%C2%B7%20DeepSeek%20%C2%B7%20Mistral%20%C2%B7%20MoE%20%C2%B7%20Mamba%20%C2%B7%20RWKV-4f46e5.svg)](#every-format--model-family)

[![Modalities](https://img.shields.io/badge/13%20Model%20Kinds-LLMs%20%C2%B7%20VLMs%20%C2%B7%20Diffusion%20%C2%B7%20Audio%20%C2%B7%20Vision%20%C2%B7%20GNN%20%C2%B7%20RL-7c3aed.svg)](#every-format--model-family)
[![Bio & Science](https://img.shields.io/badge/Bio%20%26%20Science-AlphaFold%20DB%20%C2%B7%20CellGemma%20%C2%B7%20PDB%20%C2%B7%20ESM--2-059669.svg)](#bioinformatics-deepmind-alphafold-db--cellgemma-suite)
[![Studio & API](https://img.shields.io/badge/Studio%20%26%20API-92%20Live%20Views%20%C2%B7%203--D%2FWebXR%20%C2%B7%20OpenAI%20%26%20MCP-0f766e.svg)](#local-ai-assistant-openai-api-mcp--cli)

[![Algorithms](https://img.shields.io/badge/Algorithms-1%2C041%20Interactive-purple.svg)](#1041-interactive-algorithms--1m-catalogue)
[![Languages](https://img.shields.io/badge/Languages-25%20(inc.%20Native%20RTL)-teal.svg)](#internationalisation--accessibility)
[![Tests](https://img.shields.io/badge/Tests-830%2B%20Passing-brightgreen.svg)](scripts/check_all.sh)
[![Sponsor](https://img.shields.io/badge/Sponsor-%E2%9D%A4-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/AbdullahAfifyKhalil?frequency=one-time)

[Website](https://afify.co/modeldive) · [Quick Start](#quick-start) · [Screenshots](#screenshots) · [Live Everywhere](#live-everywhere) · [Features](#features) · [Architecture](#architecture) · [Documentation](docs/README.md) · [About Us](#about-us) · [Sponsor](#support)

</div>

---

ModelDive opens machine-learning weights, graphs, datasets, and bioinformatics files directly on your machine—**100% offline, with zero telemetry and zero external Rust dependencies**. Every format reader, numerical kernel, neural runtime, 2-D/3-D renderer, LaTeX math typesetter, HTTP/OpenAI server, and MCP server lives in a single self-contained Rust workspace (`native/`), talking only to the operating system's own frameworks at run time.

## Screenshots

*Captured natively on **Qwen2.5-1.5B-Instruct**, the built-in **Algorithms** lab, **Live CellGemma**, and **DeepMind AlphaFold v6 Human p53 (`P04637`)**.*

| Overview (Dark) | Overview (Light) |
| :---: | :---: |
| ![Overview dark](docs/screenshots/overview_dark.jpg) | ![Overview light](docs/screenshots/overview_light.jpg) |
| **Live Generation Galaxy & Telemetry (Dark)** | **Logit Lens Layer Predictions (Light)** |
| ![Live dark](docs/screenshots/live_dark.jpg) | ![Inside light](docs/screenshots/inside_light.jpg) |
| **Live CellGemma Perturbation Pipeline (Dark)** | **DeepMind AlphaFold DB (`P04637`) pLDDT 3-D & Contact Map (Dark)** |
| ![Live CellGemma dark](docs/screenshots/live_cell_dark.jpg) | ![AlphaFold p53 3-D dark](docs/screenshots/bio_alphafold_dark.jpg) |
| **3-D Walk-Inside World (Dark)** | **Typeset LaTeX Math & Tensor Inspector (Dark)** |
| ![3-D World dark](docs/screenshots/world3d_dark.jpg) | ![Math dark](docs/screenshots/math_dark.jpg) |
| **1,041+ Interactive Algorithms & Complexity Fit (Light)** | **3-D Protein Structure & Contact Map (Dark)** |
| ![Algorithms light](docs/screenshots/algorithms_light.jpg) | ![Bioinformatics 3-D dark](docs/screenshots/bio_3d_dark.jpg) |

<details>
<summary><strong>Native Right-to-Left (Arabic RTL) Interface</strong></summary>

![Overview in Arabic RTL](docs/screenshots/overview_ar_light.jpg)

</details>

---

## Live Everywhere

ModelDive isn't a static weight viewer—**every major workflow runs live, streams as it computes, stays synchronised on one shared clock, and can be scrubbed, replayed, or recorded.**

| Live Mode | What You Watch & Control in Real Time |
| --- | --- |
| **Live LLM Galaxy & 6-Panel Telemetry** | Watch tokens emerge across a live 3-D probability galaxy alongside real-time entropy, top-k bars, layer-by-layer logit lens, attention arcs, residual-stream norms, and KV-cache growth. |
| **Live Multimodal & Per-Family Runners** | Dedicated live visualisers for **Diffusion & Rectified-Flow** (SD 1.x/2.x/XL/SD3/Flux step-by-step latents, TAESD previews & cross-attention), **VLMs** (image tiles → connector → answer look-back arcs), **Speech & MusicGen** (CTC strips, delay staircases & live decoded audio), **Mamba / RWKV** (O(1) state conveyor), **CNNs / Trees / SVMs** (activation maps & live decision-tree paths), **GNNs** (message passing), **RL Policies** (live Gymnasium episodes), **Time-Series** (quantile fans), **GANs/Flows** (latent morphing), and **Recommenders**. |
| **Live 3-D Walk-Inside World & WebXR VR/AR** | Step inside a running model in first person (desktop Metal 3-D or local Quest WebXR VR/AR). Drag **Temperature / Top-k / Top-p** to reshape the sampler landscape at 60–120 fps, grab **3-D steering vectors** to intervene and re-run live, or walk through multi-model halls and saved AR rooms. |
| **Live Typeset LaTeX Math & Physics Lab** | Watch real tensor numbers flow through typeset equations on every token and training step, scrub AdamW gradient descent with morphing heatmaps, tweak individual weights or LoRA deltas live, and inspect live PDE residuals in physics models. |
| **Live 3-D Datasets, Training & Agent Lab** | Stream rows into interactive GPU-instanced **3-D UMAP/t-SNE point clouds**, track live **3-D loss landscapes** during training/LoRA/DPO fine-tuning, and watch animated **Agent Lab** node wires light up with live token usage, cache hits, and cost curves. |
| **Live CellGemma (Single-Cell Perturbation)** | Dedicated live visualiser for **Google DeepMind CellGemma (`google/cellgemma-e4b`)**: pick Cellular Context (`Clinical TME` / `Primary Cells` / `Cell Lines`) and Perturbation (`Chemical` / `Cytokines` / `Clinical` / `Genetic`), watch animated fibers pulse through the **CellGemma** orb (`Cell Response − Mean = Residual Response`) as Gemma 4 E4B streams `+GENE` / `−GENE` tokens, and inspect live **Diff. Expression**, **Perturbation Effects** heatmaps, **Obs. vs. Pred.** ($r / R^2$), Stage 2 `ExpressionDecoder` MLPs, and 3-D WebXR gene constellations. |
| **Live Algorithms & Structural Biology** | Step through **1,041 animated algorithms** with live operation counters, head-to-head races, and $R^2$ complexity fits; brush live sequence alignments and explore **3-D DeepMind AlphaFold & PDB protein structures** with pLDDT confidence, PAE domain maps, and ESM contact/mutation overlays. |
| **One Shared Clock & Recordings** | Scrub a token or training step once and every view follows via [`Workspace::clock`](native/crates/studio/src/workspace.rs); record flights and sessions to **H.264 MP4** or self-contained offline **HTML replays**. |

---

## Features

### Zero-Dependency Native Engine
- **Single Rust workspace (`native/`) with zero third-party crates**: [`native/Cargo.lock`](native/Cargo.lock) contains only ModelDive's own six crates.
- **Direct OS framework bindings via FFI**: AppKit, Metal, CoreText, AVFoundation, and Accelerate on macOS; Win32, DirectWrite, GDI, and Media Foundation on Windows; native Wayland & X11, HarfBuzz/FreeType/fontconfig, and PulseAudio/ALSA on Linux.
- **Memory-mapped, offline-first, privacy-first**: opens multi-gigabyte checkpoints instantaneously with flat memory use, zero analytics, and restricted PyTorch pickle scanning that never executes embedded code.

### 3-D Walk-Inside World & WebXR VR/AR
- **3-D World**: step inside a live prompt's journey through Tokenization, Embeddings, the Layer Tower, Logit Space, the Sampler Landscape, Weight Rooms, Training Wing, Datasets Cloud, Algorithms, and Agent-Lab Networks—with first-person WASD navigation and live Temperature / Top-k / Top-p reshaping.
- **Model MRI**: fly through weight matrices slice by slice in 3-D and record flights.
- **Headset (WebXR) mode**: stream interactive 3-D scenes locally to VR/AR headsets over the built-in server.

### Every Format & Model Family
- **36 native model formats** read directly in place without Python: Safetensors (all 22 dtypes), GGUF (little- & big-endian, all 36 tensor types), legacy GGML, ONNX (`.onnx`, `.onnxtxt`, `.textproto`, all 211 ops, opset 29 / ML 5), ONNX Runtime (`.ort`), PyTorch checkpoints (`.pt`/`.pth`/`.ckpt`/`.bin` + legacy pre-0.4 `.tar`), TensorFlow SavedModel / GraphDef / Checkpoints, TFLite (all 23 types & 209 ops), Core ML (`.mlmodel` / `.mlpackage`), OpenVINO IR, ExecuTorch (`.pte` + XNNPACK/CoreML/Vulkan delegates), Keras 3 & HDF5 (v4 `EASB`/Zstd/Blosc/SZIP), Flax/JAX, Equinox, Orbax (OCDBT B-tree + Zarr v2/v3), CTranslate2, XGBoost, LightGBM, CatBoost (`.cbm`/JSON incl. categorical/CTR/text/embedding), scikit-learn, Caffe, Darknet, NCNN, MXNet, PaddlePaddle, MNN, MATLAB `.mat`, NumPy `.npy`/`.npz`, TorchServe `.mar`, and `.zip`/`.tar.*` archives. See the full generated format table in [`native/README.md`](native/README.md#supported-formats).
- **13 runnable model kinds** and **100% upstream registry coverage (2,029 / 2,029 across 12 categories: 813 `transformers`, 180 GGUF archs, 101 GGUF pre-tokenizers, 124 `mlx-lm`, 295 `diffusers` pipelines, 211 ONNX ops, 209 TFLite ops)**: decoder LLMs (Llama, Qwen, Gemma, Mistral, DeepSeek, Mixtral MoE, Phi, Mamba/Mamba-2, RWKV, and more), encoder-decoder translation, Whisper & wav2vec 2.0 speech, BERT/embedder/reranker encoders, ViT/DeiT/CLIP/VLMs, VITS/MMS-TTS speech synthesis, Stable Diffusion latent diffusion, RL policies, time-series forecasters, PyTorch Geometric GNNs, GANs & normalising flows, and recommenders.
- **Deep mechanistic interpretability**: Live generation with real-time galaxy & telemetry, Logit Lens, Attention & Head analysis, Attribution, Activation Patching, Concept Steering, Circuits, Sparse Features, Experts routing, Linear Probes, Neuron Biographies, Thought Timeline, and live typeset LaTeX **Math** equations verified numerically against the engine.

### 1,041+ Interactive Algorithms & 1M+ Catalogue
- **1,041 natively implemented algorithms** across sorting, searching, graphs, dynamic programming, geometry, string matching, cryptography, compression, numerical methods, machine learning, and structural/computational biology.
- Step-by-step animated traces, live operation counters (`comparisons`, `swaps`, `reads`, `writes`), head-to-head **Algorithm Races**, empirical complexity curve fitting ($R^2$ vs. theoretical $O(\cdot)$), 3-D visualisations, and a searchable 1M+ algorithm catalogue.

### Bioinformatics, DeepMind AlphaFold DB & CellGemma Suite
- **Native DeepMind AlphaFold DB, UniProtKB, RCSB PDB & InterPro integration**: search proteins by gene or name on UniProt, fetch **DeepMind AlphaFold predicted 3-D structures (mmCIF) + PAE matrices** and **experimental RCSB PDB structures** natively (zero crates, local disk cache, respects offline mode), and overlay **InterPro** domain annotations.
- **Native DeepMind CellGemma (`google/cellgemma-e4b`) & Live Cell Mode**: auto-detects CellGemma checkpoints (Gemma 4 E4B backbone + extended HGNC gene vocabulary + Stage 2 `decoders/<dataset>/` `ExpressionDecoder` MLPs), builds structured single-cell prompts from presets or AnnData (`.h5ad`) cells, streams live `+GENE` / `−GENE` residual shifts (`Cell Response − Mean = Residual Response`), and renders live **Diff. Expression**, **Perturbation Effects**, **Obs. vs. Pred.**, and 3-D WebXR constellations.
- **AlphaFold structural analysis & 33 traced biology algorithms**: interactive 3-D **pLDDT confidence colouring** (Very High / Confident / Low / Very Low + IDR disorder warnings), **PAE rigid domain segmentation & heatmap**, **TM-score / GDT-TS / RMSD / lDDT** predicted-vs-experimental structural superposition, **DSSP backbone secondary structure & Ramachandran $(\phi,\psi)$**, **Relative Contact Order**, **3Di-style structural alphabet alignment**, **Kyte–Doolittle hydropathy & isoelectric point**, plus **Turner 2004** nearest-neighbour RNA folding.
- Clean-room native file readers for **FASTA, FASTQ, SAM, BAM, CRAM v3.0 & v3.1 (rANS Nx16, Arithmetic, FQZcomp, `tok3`, `.crai` slice streaming), VCF, BCF, GFF/GTF, BED, CSIv1 (`.csi` for >512 Mb chromosomes), PDB, mmCIF, Newick, AnnData (`.h5ad`), and mzML**, paired with a genome browser, Contact Map, phylogenetic tree viewer, and ESM-2 protein language model runner.

### Data Prep & 3-D Datasets
- Native **JSONL, CSV/TSV, Parquet, Arrow, Hugging Face Hub, and Kaggle** browser with data profiling, cleaning pipelines, transforms, charts, contamination checks, and interactive **Datasets 3-D** point-cloud exploration.

### Training, Fine-Tuning, Editing & Quantisation
- **Design & Canvas**: assemble models from 100+ architecture blocks and templates with live parameter/FLOP/activation/KV-cache accounting, or build end-to-end visual pipelines.
- **Train & Fine-Tune**: native training for MLPs, CNNs, LSTMs, GRUs, and decoders plus **LoRA, QLoRA, DPO, SimPO, and ORPO** fine-tuning with loss landscapes, checkpoint drift time-machines, and TensorBoard/W&B/MLflow run viewers.
- **Convert, Quantise & Merge**: GGUF K-quants & I-quants with importance matrices (`imatrix`), GPTQ, AWQ, HQQ, EXL2, clean-room **QuIP# E8P** (2-bit lattice quantisation with algebraic Hadamard transforms), QuaRot offline Hadamard rotation, MLX export, **Linear / SLERP / Task Arithmetic / TIES / DARE** model merging, and layer-slicing franken-models.

### Local AI Assistant, OpenAI API, MCP & CLI
- **One unified capability catalog (540+ typed capabilities)** exposed simultaneously through:
  - The built-in **Ask AI** assistant (works with local or user-configured hosted models).
  - A local `127.0.0.1` **HTTP API** (`/v1/call/*`, OpenAPI 3.1 at `/openapi.json`) and **OpenAI-compatible routes** (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`).
  - A native **Model Context Protocol (MCP)** server over `stdio` (`modeldive mcp`) and Streamable HTTP (`/mcp`) with scoped bearer tokens and per-action confirmation sheets.
  - A full-featured **CLI** (`modeldive summary`, `tensors`, `health`, `diff`, `trust`, `eval`, `parity`, `quantize`, `merge`, `finetune`, `call`, and more).

### Internationalisation & Accessibility
- **25 interface languages** built in, including native **Right-to-Left (RTL)** layout mirroring for Arabic (`ar`), Hebrew (`he`), Persian (`fa`), and Urdu (`ur`).
- Carefully tuned **Light and Dark themes** verified for WCAG AA text contrast ($\ge 4.5:1$), full keyboard navigation, and offline self-contained HTML replay exports.

---

## Quick Start

All you need is a stable **Rust toolchain** ([rustup.rs](https://rustup.rs))—no external crates, no Python runtime, and no network downloads required to compile.

### Build from source

```bash
git clone https://github.com/AbdullahAfifyKhalil/ModelDive.git
cd ModelDive/native
cargo build --release
```

> **Platform prerequisites:**
> - **macOS (Apple Silicon & Intel):** None — uses AppKit, CoreText, Accelerate, and Keychain.
> - **Windows (x86_64, MSVC):** None — uses Win32, DirectWrite, GDI, and Media Foundation.
> - **Linux (x86_64):** Install the X11 development headers (`sudo apt-get install libx11-dev` on Debian/Ubuntu or `sudo dnf install libX11-devel` on Fedora).

### Launch & CLI examples

```bash
# Open the desktop GUI
./target/release/modeldive

# Open any local model file, folder, or Hugging Face repo
./target/release/modeldive path/to/model.gguf
./target/release/modeldive path/to/Qwen2.5-1.5B-Instruct

# Terminal inspection (JSON)
./target/release/modeldive summary path/to/model
./target/release/modeldive health path/to/model
./target/release/modeldive diff model_a model_b
./target/release/modeldive trust path/to/model report report.html

# Start local OpenAI-compatible API + /v1 capability API + /mcp on 127.0.0.1
./target/release/modeldive serve path/to/model 8765

# Start MCP server over stdio (for MCP-compatible clients)
./target/release/modeldive mcp --model path/to/model

# Explore DeepMind AlphaFold structures, UniProt, experimental PDBs, and CellGemma natively
./target/release/modeldive bio uniprot TP53
./target/release/modeldive bio alphafold P04637 compare=1TUP
./target/release/modeldive bio pdb 1UBQ
./target/release/modeldive bio cellgemma path/to/cellgemma-e4b context=cell_lines kind=chemical perturbation=Imatinib

# Call any of the 540+ capabilities directly from the shell
./target/release/modeldive capabilities
./target/release/modeldive call view.logit_lens.run --model path/to/model --json '{"prompt":"The capital of France is"}'
```

### Run checks & tests

```bash
# Release build (warnings as errors), 830+ workspace tests, clippy, and cross-target checks
scripts/check_all.sh

# Include Python reference parity suites (requires .venv with torch/transformers)
scripts/check_all.sh --parity
```

---

## Architecture

ModelDive's native workspace is structured into six clean, zero-dependency crates:

```text
ModelDive/
├── native/
│   ├── crates/
│   │   ├── core/       # 36 model format readers, bioinformatics (SAM/BAM/CRAM/PDB/VCF/Turner 2004),
│   │   │               # dataset containers (Parquet/Arrow), codecs, algebraic Hadamard & E8P, JSON/HTTP
│   │   ├── analysis/   # Streaming stats, spectral/SVD analysis, linear algebra, PCA/t-SNE/UMAP, metrics
│   │   ├── engine/     # Inference runners (13 model kinds), tokenizers, training/LoRA/DPO,
│   │   │               # quantisation (GGUF/GPTQ/AWQ/HQQ/EXL2/QuIP#), merging, interpretability hooks
│   │   ├── ui/         # Zero-dependency 2-D/3-D renderer, LaTeX math typesetter, OS window/font FFI,
│   │   │               # light/dark themes, native RTL layout engine
│   │   ├── studio/     # 92 views, 1,041+ algorithms, 3-D world, WebXR headset server, MCP/HTTP server,
│   │   │               # unified capability catalog, 25 language tables
│   │   └── cli/        # Single `modeldive` binary (GUI launcher + headless server + MCP + CLI)
│   ├── packaging/      # macOS .app/.dmg, Windows .zip/.msi, Linux .deb/AppImage recipes
│   └── ARCHITECTURE.md # Detailed contributor crate map and extension guides
├── docs/               # Documentation index, production notes, weight-only lab guide, screenshots
├── scripts/            # Local CI runner (check_all.sh), README table generator, link checker
└── src/modeldive/      # Earlier Python prototype & weight-only analysis lab (`llm-diving`)
```

---

## Contribute & Good First Issues

Contributions are warmly welcome! ModelDive is designed to be hacked on easily without wrangling dependency trees.

Great ways to get involved:
- **New model formats & architectures** — add a reader in `native/crates/core/src/readers/` or a family spec in `native/crates/engine/src/family/`.
- **New ONNX / graph operators & kernels** — extend `native/crates/engine/src/graph/` with parity tests.
- **Interactive algorithms** — add visual step-by-step traces to the Algorithms lab.
- **Translations** — add or refine a tab-separated language file in `native/crates/studio/assets/lang/` (keeping `{0}` placeholders intact).
- **Linux & Windows hands-on testing** — report platform quirks, packaging feedback, or Wayland support improvements.

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`native/ARCHITECTURE.md`](native/ARCHITECTURE.md) before opening a pull request, and check open items in [`native/ROADMAP.md`](native/ROADMAP.md).

---

## Support

ModelDive is built by **[Afify Enterprises](https://afify.co)** as **100% free, MIT-licensed, offline-first** software with zero telemetry and zero paywalls.

If ModelDive has been useful to you and you would like to say thank you, optional **[one-time](https://github.com/sponsors/AbdullahAfifyKhalil?frequency=one-time)** or **[monthly](https://github.com/sponsors/AbdullahAfifyKhalil)** sponsorship is open on GitHub Sponsors — completely voluntary, with no perks, obligations, or promises attached.

[![One-Time Support](https://img.shields.io/badge/One--Time%20Support-%E2%9D%A4%20No%20Subscription-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/AbdullahAfifyKhalil?frequency=one-time)
[![Monthly Sponsor](https://img.shields.io/badge/Monthly%20Sponsor-GitHub%20Sponsors-db2777?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/AbdullahAfifyKhalil)

See [`SPONSORS.md`](SPONSORS.md) for details.

---

## Earlier Python Prototype (`llm-diving`)

The repository also retains the earlier Python package and static weight-only analysis laboratory (`src/modeldive`, CLI `llm-diving`) documented in [`docs/lab.md`](docs/lab.md). Active development focuses on the zero-dependency native Rust application in [`native/`](native/README.md).

---

## About Us

ModelDive is built by **[Afify Enterprises](https://afify.co)** (*software · hardware · media*), led by **Abdullah Afify** ([@AbdullahAfifyKhalil](https://github.com/AbdullahAfifyKhalil)).

In our pursuit to build our own models under **[The Afify LLM Project](https://afify.co/afify-llm)**, we needed a real microscope to open existing models, read their architectures, and help us design and verify our own without black boxes. Once we forged ModelDive, we decided to give it to the entire world under the MIT License.

- **ModelDive Product Page**: [**afify.co/modeldive**](https://afify.co/modeldive) — interactive Live simulator, full gallery, architecture explorer, and origin story
- **The Afify LLM Project**: [**afify.co/afify-llm**](https://afify.co/afify-llm) — the multimedia model research initiative that gave birth to ModelDive
- **Website**: [**afify.co**](https://afify.co) · **Other Open Source**: [**Egy-Names**](https://afify.co/egy-names)

---

## Licence

ModelDive is 100% open-source software licensed under the **MIT License** — see [`LICENSE`](LICENSE) and [`native/THIRD_PARTY_NOTICES.md`](native/THIRD_PARTY_NOTICES.md).

Created and maintained by **[Afify Enterprises](https://afify.co)** / **Abdullah Afify** ([@AbdullahAfifyKhalil](https://github.com/AbdullahAfifyKhalil)).
