<div align="center">

<img src="assets/banner.jpg" alt="ModelDive — Zero-Dependency AI & Biology Studio" width="100%" />

<br />

<img src="assets/logo.png" alt="ModelDive Logo" width="132" />

# ModelDive

**One native, zero-dependency Rust app to open, inspect, run, visualise in 3-D/VR, edit, quantise, benchmark, and teach every AI model family, algorithm, and bioinformatics format locally.**

**[afify.co/modeldive](https://afify.co/modeldive)** — interactive Live simulator (LLM Galaxy, CellGemma, 3-D/VR, AlphaFold DB), full capture gallery, 6-crate explorer, and the story behind ModelDive.

<p>
<a href="https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest"><img src="https://img.shields.io/github/v/release/AbdullahAfifyKhalil/ModelDive?label=Download%20App&color=0d9488&logo=github&style=for-the-badge" alt="Download App" /></a>
<a href="https://github.com/sponsors/AbdullahAfifyKhalil?frequency=one-time"><img src="https://img.shields.io/badge/Sponsor%20This%20Developer-%E2%9D%A4%20One--Time%20or%20Monthly-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor this developer" /></a>
<a href="https://afify.co/modeldive"><img src="https://img.shields.io/badge/Live%20Demo-afify.co%2Fmodeldive-17191c?style=for-the-badge" alt="afify.co/modeldive" /></a>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero External Crates](https://img.shields.io/badge/Rust-Zero%20External%20Crates-orange.svg)](native/Cargo.lock)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20%C2%B7%20Windows%20%C2%B7%20Linux-lightgrey.svg)](#quick-start)
[![CI](https://github.com/AbdullahAfifyKhalil/ModelDive/actions/workflows/native.yml/badge.svg)](https://github.com/AbdullahAfifyKhalil/ModelDive/actions/workflows/native.yml)

[![Model Formats](https://img.shields.io/badge/Formats-36%20Native%20(GGUF%20%C2%B7%20Safetensors%20%C2%B7%20ONNX%20%C2%B7%20PyTorch%20%C2%B7%20MLX)-2563eb.svg)](#every-format--model-family)
<!-- upstream-badge:start -->
[![Upstream entries recognised](https://img.shields.io/badge/Upstream%20Entries%20Recognised-2%2C014%20of%202%2C014-0891b2.svg)](#every-format--model-family)
<!-- upstream-badge:end -->
[![LLM Families](https://img.shields.io/badge/LLMs-100%2B%20Families%20(Llama%20%C2%B7%20Qwen%20%C2%B7%20Gemma%20%C2%B7%20DeepSeek%20%C2%B7%20Mistral%20%C2%B7%20Phi%20%C2%B7%20MoE%20%C2%B7%20Mamba%20%C2%B7%20RWKV%20%2B%20more)-4f46e5.svg)](#every-format--model-family)

[![Modalities](https://img.shields.io/badge/13%20Model%20Kinds-LLMs%20%C2%B7%20VLMs%20%C2%B7%20Diffusion%20%C2%B7%20Audio%20%C2%B7%20Vision%20%C2%B7%20GNN%20%C2%B7%20RL-7c3aed.svg)](#every-format--model-family)
[![Bio & Science](https://img.shields.io/badge/Bio%20%26%20Science-AlphaFold%20DB%20%C2%B7%20CellGemma%20%C2%B7%20PDB%20%C2%B7%20ESM--2-059669.svg)](#bioinformatics-deepmind-alphafold-db--cellgemma-suite)

[![Live Views](https://img.shields.io/badge/Studio-92%20Live%20Views-0d9488.svg)](#live-everywhere)
[![3-D & WebXR](https://img.shields.io/badge/Spatial-3--D%20World%20%26%20WebXR%20VR-6366f1.svg)](#3-d-walk-inside-world--webxr-vrar)
[![OpenAI & MCP](https://img.shields.io/badge/MCP-Claude%20Code%20%C2%B7%20Antigravity%20%C2%B7%20Codex%20%C2%B7%20OpenCode%20%C2%B7%20Cursor-0284c7.svg)](#connect-ai-agents-via-mcp-1-click-setup)

[![Algorithms](https://img.shields.io/badge/Algorithms-1%2C041%20Interactive-purple.svg)](#1041-interactive-algorithms--custom-catalogues)
[![Languages](https://img.shields.io/badge/Languages-25%20(inc.%20Native%20RTL)-teal.svg)](#internationalisation--accessibility)
[![Sponsor this developer](https://img.shields.io/badge/Sponsor%20This%20Developer-%E2%9D%A4%20GitHub%20Sponsors-ea4aaa?logo=githubsponsors&logoColor=white)](SPONSORS.md)

[Download App](https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest) · [Website](https://afify.co/modeldive) · [Quick Start](#quick-start) · [Screenshots](#screenshots) · [Mindbreaker](#mindbreaker) · [Live Everywhere](#live-everywhere) · [Features](#features) · [Architecture](#architecture) · [Documentation](docs/README.md) · [About Us](#about-us) · [Sponsor](#sponsor-this-developer)

</div>

---

ModelDive is the **zero-Python, offline-first native Rust studio for mechanistic interpretability, local GGUF/safetensors inspection, and live execution** — plus an integrated Bioinformatics, 3-D/WebXR, and 1,041-Algorithm workspace in one self-contained binary. Every format reader, numerical kernel, neural runtime (Accelerate AMX + NEON on Apple Silicon, with Metal MPS for long F32 batches), 2-D/3-D renderer, LaTeX math typesetter, OpenAI `/v1` server (including `/v1/embeddings` and `tools`), and MCP server lives in `native/` with **zero third-party Rust crates** and **zero telemetry**. *(Aside from the toggleable GitHub Releases update check, network access happens only on explicit user actions; OS networking/TLS uses macOS Secure Transport / `curl` / `openssl`, Linux `libssl` / `curl` / `openssl`, and Windows `curl.exe`.)*

## What's new in v0.6.0

- **[Mindbreaker](#mindbreaker)**: take any model apart in 3-D, change it down to one number, see what changed, teach it with your data and save it.
- **3-D world for every kind of model**: walk from what a model reads, past a wall for each layer with its real numbers, to its answer.
- **What it relies on** explains voices, music and pictures too: which words they rest on.
- **Every page shows you around** the first time you open it, on the real controls. **Show me** plays it again.
- **Eight engines** on Home, each a press away.

### New in v0.5.1

- **A smooth headset**: lessons keep moving without a stop, and models and worlds open with far fewer lost frames, measured on a Meta Quest 3S.
- **Windows**: a 64-bit installer that goes to `Program Files` and updates over 0.5.0, and Deploy commands that work in PowerShell.
- **Linux and Homebrew**: a service made from the AppImage starts by itself, and the Homebrew steps work with today's Homebrew.

### New in v0.5.0

- **A whole course, from zero to a model at work**: 235 short lessons in nine levels, with practice, a placement test and thirteen guided projects that check what you really made.
- **Code lab**: learn Python inside the app. Write a program, run it, see every step, and have 40 exercises checked, with nothing to install.
- **Data prep, training, tests, conversion and the local server** lead into each other, with practice data one press away.
- **Every page was looked at again**: twenty were rebuilt in depth, and results say in words what they mean.
- **Benchmark** works for every kind of model the app opens.

### New in v0.4.14

- **Start here**: a course from zero for people new to AI, with moving pictures, a voice, and something to try in every lesson. **Why?** beside every view opens the idea behind it.
- **Ready models**: 85 checked models from Hugging Face, grouped by what they do. One press to use or download, or search the whole Hub without leaving the app.
- **Equations in Live**: watch what is being calculated, with the run's real numbers, for models, algorithms, datasets and biology.
- **Every scikit-learn model that predicts now runs**, and matches scikit-learn's own numbers.
- **Use the AI tool you already have** (Claude Code, Codex, Gemini, Cursor and others) in the built-in assistant, without a key.
- **The headset** has the lessons, the ready models and the running equations too.
- **One-press updates** on macOS, Windows and Linux.

Everything that changed: [`CHANGELOG.md`](CHANGELOG.md).

---

## Mindbreaker

**Take any model apart, change it, and see what changed.** Open a model and it stands on a table in 3-D, in pieces you can hold.

- **Drag and drop**: move a block, swap two, double one, take one out, or put in a block from another model. In a headset you do it with your hands.
- **Everything can be changed**: a whole block, one tensor, a row, a column or a single number. Turn it up or down, add noise, prune it, or steer a behaviour you describe with your own examples.
- **Every kind of model**: text, pictures, sound, tables, graphs, forecasts, recommenders and game players, not only language models.
- **Before and after, side by side**: both models answer the same question, and are measured on the same data: score, how far the answers moved, and which pieces changed.
- **Teach it with your data**: a few examples are enough to start. What it learns is kept only if it does better on examples it was not taught.
- **Your file never changes**: changes stay in memory until you save a new model, or a small recipe that makes the same changes again.

## Eight engines, all our own

Written in Rust for this app, with no third-party crates and no Python.

| Engine | What it does |
| :--- | :--- |
| **Reading** | Opens every common model file, looks at any weight, and never runs code hidden in a file. |
| **Running** | Text, pictures, sound, tables, graphs, forecasts, games and biology, on your processor or graphics card. |
| **Training** | From nothing, by fine-tuning with LoRA, or by teaching any kind of model in Mindbreaker, with your own data. |
| **Editing** | [Mindbreaker](#mindbreaker): move, silence or change any part of any model. |
| **Converting** | Makes models smaller, changes their format, merges them and adds adapters. |
| **Analysing** | Shows what an answer relies on, how healthy the weights are and how good the model is. |
| **3-D** | Every model at work in 3-D, on the screen or in a headset. Every model becomes a world to walk through. |
| **Pipelines** | Connects models, data and tools into one flow with blocks you drag. |

---

## Screenshots

*Captured natively on **ModelDive v0.3.4** (Simple & Advanced Home, Onboarding, Spotlight Tour), **Qwen2.5-1.5B-Instruct**, the built-in **Algorithms** lab, **Live CellGemma**, and **DeepMind AlphaFold v6 Human p53 (`P04637`)**.*

| Home · Simple Mode & Animated Learning Path (Light) | Home · Advanced Mode & Workflows (Dark) |
| :---: | :---: |
| ![Home Simple Light](docs/screenshots/home_light.jpg) | ![Home Advanced Dark](docs/screenshots/home_dark.jpg) |
| **Overview (Dark)** | **Overview (Light)** |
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

ModelDive isn't a static weight viewer — **every major workflow runs live, streams as it computes, stays synchronised on one shared clock, and can be scrubbed, replayed, or recorded.**

> [!IMPORTANT]
> **One Shared Clock Across All 96 Views:** Scrub a token, attention step, or training epoch once and every open panel updates in lockstep via [`Workspace::clock`](native/crates/studio/src/workspace.rs). Record any session or 3-D camera flight straight to **H.264 MP4**, **GIF**, or a self-contained offline **HTML replay**.

| Live Workflow | What You Watch & Control in Real Time |
| :--- | :--- |
| **Live LLM Galaxy & 6-Panel Telemetry** | Watch tokens emerge across a live 3-D probability galaxy alongside real-time entropy $H(p)$, top-$k$ probability bars, layer-by-layer Logit Lens, attention arcs, residual-stream norms, and KV-cache growth. |
| **Live Multimodal & Per-Family Runners** | Dedicated live visualisers for **Diffusion & Rectified-Flow** (SD 1.x / 2.x / XL / SD3 / Flux step-by-step latents, TAESD previews & cross-attention), **VLMs** (image tiles → connector → answer look-back arcs), **Speech & MusicGen** (CTC strips, delay staircases & live decoded audio), **Mamba / RWKV** ($O(1)$ state conveyor), **CNNs / Trees / SVMs**, **GNNs** (message passing), **RL Policies** (live Gymnasium episodes), **Time-Series** (quantile fans), **GANs/Flows**, and **Recommenders**. |
| **Live 3-D World & WebXR VR/AR** | Step inside a running model in first person (native Metal 3-D or local Quest WebXR VR/AR). Drag **Temperature / Top-k / Top-p** to reshape the sampler landscape in real time (60–120 fps measured on Apple Silicon), grab **3-D steering vectors** to intervene live, or put on a headset and walk through four worlds: AI models, algorithms, datasets and biology. |
| **Live Typeset LaTeX Math & Physics Lab** | Watch real tensor values flow through typeset equations on every token and training step, scrub AdamW gradient descent with morphing heatmaps, tweak individual weights or LoRA deltas live, and inspect live PDE residuals. |
| **Live 3-D Datasets, Training & Agent Lab** | Stream rows into GPU-instanced **3-D UMAP/t-SNE point clouds**, track live **3-D loss landscapes** during LoRA / QLoRA / DPO fine-tuning, and watch animated **Agent Lab** node wires light up with live token usage, cache hits, and cost curves. |
| **Live CellGemma (Single-Cell Perturbation)** | Dedicated live visualiser for **Google DeepMind CellGemma (`google/cellgemma-e4b`)**: choose Cellular Context (`Clinical TME` / `Primary Cells` / `Cell Lines`) and Perturbation (`Chemical` / `Cytokines` / `Clinical` / `Genetic`), watch animated fibers pulse through the **CellGemma** orb as Stage 1 `+GENE` / `−GENE` residual tokens stream, and inspect quantitative **Diff. Expression**, **Perturbation Effects**, **Obs. vs. Pred.** ($r / R^2$, driven by a Stage 2 `ExpressionDecoder` or observed `.h5ad` baseline), and 3-D WebXR gene constellations. |
| **Live Algorithms & Structural Biology** | Step through **1,041+ animated algorithms** with live operation counters, head-to-head races, and $R^2$ complexity fits; brush sequence alignments and explore **3-D DeepMind AlphaFold & PDB protein structures** with pLDDT confidence, PAE domain maps, and ESM contact/mutation overlays. |

---

## Real-Hardware Matrix

CI tests every change on Linux and compiles it for macOS and Windows; pull requests and releases run the full test suite on all three. On top of that, ModelDive has been run by hand on the real machines below. Those hands-on checks are done during development, not repeated for every release:

| Environment | Hardware Tested | Status |
| :--- | :--- | :--- |
| **macOS** | Physical Apple Silicon Mac: Accelerate AMX + NEON by default, Metal MPS for long F32 batches (512+ tokens); `MODELDIVE_METAL_WEIGHTS=1` turns on the resident Metal kernels (`F32/F16/BF16/Q8_0/Q4_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS`) + notarized universal `.dmg` | Tested by hand |
| **Windows 11** | Physical Intel Core i5-1334U + Iris Xe + Win32/DirectWrite (60 FPS, 39 MB RSS) + live UI Automation tree | Tested by hand |
| **Linux Desktop** | Physical Ubuntu 24.04.1 LTS + Native Wayland (78 ms first frame) + X11 + live AT-SPI2 | Tested by hand |
| **NVIDIA CUDA** | Real NVIDIA Tesla T4 (15 GB VRAM, CUDA 13) + `CUDA cuBLAS + AVX2/FMA` + persistent VRAM `ResidentBuf` + LAPACK `dsyevd_` | Tested by hand |
| **Meta Quest 3S (VR/AR)** | Physical Meta Quest 3S (Meta Quest Browser WebXR over local HTTPS + keypad pairing with a 6-digit code & live 3-D sync) | Tested by hand during development; other WebXR headsets use the same standard page but have not been tried |

---

## Features

<div align="center">

[Native Engine & GPU](#zero-dependency-native-engine--hardware-detection) · [Connect AI Agents (MCP)](#connect-ai-agents-via-mcp-1-click-setup) · [Onboarding, Simple Mode & Tour](#onboarding-simple-vs-advanced--spotlight-tour) · [3-D World & VR](#3-d-walk-inside-world--webxr-vrar) · [Formats & Families](#every-format--model-family) · [1,041+ Algorithms](#1041-interactive-algorithms--custom-catalogues) · [Bioinformatics & CellGemma](#bioinformatics-deepmind-alphafold-db--cellgemma-suite) · [Convert, Quantise & Train](#convert-quantise-merge--fine-tune) · [AI Assistant, API & MCP](#local-ai-assistant-openai-api-mcp--cli) · [Languages & A11y](#internationalisation--accessibility)

</div>

<br />

### Start Here: AI From Zero

- **A course for someone who has never heard of a token:** 238 short animated, narrated lessons in nine levels, each with something to move by hand and one question at the end, and a button that shows the same thing in the app for real. A placement test finds your level.
- **Practice that corrects itself:** exercises with fresh numbers every time, and what you missed comes back later.
- **Python, from the first line:** fourteen lessons and the **Code lab**, a page where you write Python and run it with nothing to install. 40 exercises are checked for you, errors are explained in plain words, and *Step by step* shows what every line did.
- **Thirteen guided projects with the real tools:** write your first programs, clean data, predict sales, answer from your own pages, give a model a tool, train, build a small language model from nothing, fine-tune, test, shrink, serve it to other programs, and finish with your own data. The app checks each step from what you really made.
- **The same path in the headset**, with one shared place in it.
- **"Why?" beside every view:** the ideas it rests on, each a short lesson that ends on the numbers you were looking at.
- **Ready models from Hugging Face:** pick what you want to do (chat, translate, recognise a picture, predict from a table…) and press Use. Search, downloads you can pause, and Hugging Face's own service are on the same page.
- **Equations in Live:** what is being calculated now, as formulas with the run's real numbers.

### Zero-Dependency Native Engine & Hardware Detection

Every format parser, math kernel, neural runner, 2-D/3-D renderer, LaTeX typesetter, HTTP/OpenAI server, and MCP server lives inside `native/` with **zero third-party Rust crates** ([`native/Cargo.lock`](native/Cargo.lock) contains only ModelDive's own 6 workspace crates). "Zero-dependency" is about the code we build from: like any desktop app, ModelDive uses what the operating system provides. On Linux that means glibc 2.35 or newer, the X11 / Wayland, FreeType, HarfBuzz and fontconfig libraries, and the `curl` and `openssl` programs for downloads and for the headset server's certificate; the `.deb` installs what is missing.

| Platform | Native OS Frameworks (Direct FFI) | Key Runtime Guarantees |
| :--- | :--- | :--- |
| **macOS** *(Apple Silicon & Intel)* | AppKit, Metal, CoreText, AVFoundation, Accelerate, Keychain | Zero-copy `IOSurface` 120 Hz ProMotion, Retina 2× rendering, VoiceOver |
| **Windows** *(x86\_64 MSVC)* | Win32, DirectWrite, WIC, Media Foundation, COM Dialogs, Credential Manager, UI Automation | Native `MapViewOfFile` mmap, `DwmFlush` vsync, NVIDIA NVML / WMI-DXGI GPU telemetry, MSI `PATH` |
| **Linux** *(x86\_64 & ARM64)* | Native Wayland & X11, HarfBuzz / FreeType / fontconfig, XDG Desktop Portal, Secret Service D-Bus, PulseAudio / ALSA | NVIDIA NVML / `nvidia-smi` / CUDA / Vulkan / DRM-sysfs GPU detection, Ubuntu 22.04 glibc baseline, `.deb` / AppImage |

> [!TIP]
> **Instant, Safe & Self-Updating:** Multi-GB checkpoints are memory-mapped with flat RAM usage, zero telemetry, and a restricted PyTorch pickle scanner that never executes embedded Python bytecode. A quiet once-a-day **GitHub Releases check** (switch it off in Settings) notifies you in the top bar whenever a new version ships, with a signature- and SHA-256-verified 1-click updater modal.

---

### Onboarding, Simple vs. Advanced & Spotlight Tour

ModelDive is built to welcome newcomers learning ML & AI from scratch while keeping all 96 pro interpretability and engineering tools one click away:

| Personalised 5-Step Onboarding Wizard (Light) | Interactive In-App Spotlight Tour (Dark) |
| :---: | :---: |
| ![Personalised Onboarding Wizard](docs/screenshots/onboarding_light.jpg) | ![Interactive Spotlight Tour](docs/screenshots/tour_spotlight_dark.jpg) |

- **5-Step Personalised Onboarding Wizard** — Connects your AI (a tool you already have, an API key, or a local server) and tunes your experience level, primary goal, active workspace modules, theme, language, and starting screen with live preview and instant rollback on Skip *(re-open anytime via **Personalise** on Home or **Settings**)*.
- **App-Wide `Simple | Advanced` Layout** — Starts in a calm, distraction-free **Simple** mode by default with plain-English **Beginner Guides** across views; flip the single top-bar **`Simple | Advanced`** switch *(or `⇧⌘A`)* anytime to reveal all 96 pro views and controls across the whole app.
- **Animated ML & AI Learning Path + Instant Offline Demo** — Home opens with a 5-step visual curriculum (**Neural Networks → Tokens → Live Predictions → Attention → Interactive Course & 1,041+ Algorithms**) with live pure-vector motion-graphic previews, a 1-click `<1 MB` offline Demo AI, authentic vector **Hugging Face** and **Kaggle** icons, color-coded Goal cards, and clean single-line horizontally scrollable strips.
- **7-Step Interactive In-App Spotlight Tour** — Works reliably across macOS, Windows, and Linux (Wayland & X11): dims the window around a live, clickable spotlight cutout on real UI landmarks (`Open…`, `Simple | Advanced`, `Sidebar`, `Workspace`, `Mindbreaker`, `Ask AI`, `Settings`) with live completion checkmarks, pointer beaks, and full RTL mirroring.
- **Every page shows you around** — The first time you open a page, a pointer acts out its two to four most important actions in front of you: it presses, types, slides and drags on the real controls, with one plain sentence each. Nothing on the page is changed. A press anywhere ends it, **Show me** in the page header plays it again, and Settings turns it off.
- **Vector Icons & Hoverable Markdown `ⓘ` Popovers** — Every sidebar tool carries a crisp vector icon, and hovering **`ⓘ`** beside any view header opens structured guides with headings, code chips, and step-by-step workflows.

---

### 3-D Walk-Inside World & WebXR VR/AR

Step physically inside a running neural network on desktop (Metal 3-D) or stream the live scene straight to a VR/AR headset over your local network.

| 3-D Walk-Inside World | Typeset Live LaTeX Math & Tensor Inspector |
| :---: | :---: |
| ![3-D World dark](docs/screenshots/world3d_dark.jpg) | ![Math dark](docs/screenshots/math_dark.jpg) |

- **3-D World (`WASD` + Mouse)** — Walk a live prompt through **Tokenization → Embeddings → Layer Tower → Logit Space → Sampler Landscape → Weight Rooms → Training Wing → Datasets Cloud → Algorithms → Agent-Lab Networks**. Drag **Temperature / Top-k / Top-p** to deform the sampler terrain live, or grab **3-D steering vectors** to intervene and re-run on the spot.
- **Model MRI** — Slice through multi-gigabyte weight matrices layer-by-layer in 3-D and export smooth camera-flight recordings.
- **Headset (WebXR) Mode** — Press **Turn on with Wi-Fi**, scan the QR code or open the link in the headset's browser, type the six digits, and enter VR or passthrough AR. Nothing to install on the headset, and no terminal. The models run on your computer and stream to the headset.
  - **Four worlds behind four doors**: AI models, algorithms, datasets and biology, with Home in every menu.
  - **AI models as a shelf of moving pictures**: each card shows what that kind of model does. Nine small trained models come with the app, beside the ones you open.
  - **Networks that run in front of you**: every layer is built from its real numbers, and the signal walks through it step by step.
  - **Hands or controllers**: come closer, turn, resize, pick parts up, go inside and **Dive** through the model; one controller alone does everything.
  - **USB cable (optional)**: a button opens Google's page for its free tool, and ModelDive sets it up once it is downloaded.

| The hall: four worlds | The shelf of AI models |
| :---: | :---: |
| ![VR hall with four doors](docs/screenshots/vr_hall.jpg) | ![VR shelf of AI models](docs/screenshots/vr_models.jpg) |

*The headset page, rendered in the WebXR simulator.*

---

### Every Format & Model Family

ModelDive natively reads **36 model formats** without Python, executes **13 model kinds**, and recognises every entry of the upstream registries it tracks.

| Category | Coverage Highlights |
| :--- | :--- |
| **100+ LLM & Sequence Families** | Llama 1–4, Qwen 2/2.5/3, Gemma 1–3, DeepSeek v2/v3/R1, Mistral/Mixtral MoE, Phi, Falcon, Command-R, Granite, SmolLM, OLMo, Yi, InternLM, StarCoder, GPT-2/J/NeoX, Mamba / Mamba-2 and RWKV. Hybrid SSMs (Jamba, Zamba, Falcon-H1) open and can be inspected; they do not run yet |
| **13 Runnable Model Kinds** | Decoder LLMs, Encoder-Decoder Translation, Whisper & wav2vec 2.0 Speech, BERT / Embedders / Rerankers, ViT / DeiT / CLIP / VLMs, VITS / MMS-TTS Speech Synthesis, Stable Diffusion / SD3 / Flux Latent Diffusion, RL Policies, Time-Series Forecasters, PyTorch Geometric GNNs, GANs & Normalising Flows, and Recommenders |

**Recognised is not the same as runnable, so here are both.** ModelDive follows the lists that the upstream projects publish. *Recognised* means it knows the entry: the file opens, the type is named, tensors and config can be inspected. For kinds of model, the last three columns say whether that type's family has a native runner today:

<!-- upstream:start -->
| Upstream list | Recognised | Runs | Partly (some formats or variants) | Inspect only |
| :--- | ---: | ---: | ---: | ---: |
| `transformers` model types | 813 / 813 | 136 | 573 | 104 |
| GGUF architectures | 180 / 180 | 126 | 31 | 23 |
| `mlx-lm` models | 124 / 124 | 94 | 17 | 13 |
| `diffusers` pipelines | 295 / 295 | 2 | 108 | 185 |
| ONNX operators | 211 / 211 |  |  |  |
| TFLite operators | 209 / 209 |  |  |  |
| GGUF pre-tokenizers | 101 / 101 |  |  |  |
| GGUF tensor types | 36 / 36 |  |  |  |
| TFLite tensor types | 23 / 23 |  |  |  |
| safetensors dtypes | 22 / 22 |  |  |  |

<sub>Counted from the code. Upstream lists as of 2026-11-24. The run columns are per model family: a type in a family that runs can still use a layer ModelDive does not have.</sub>
<!-- upstream:end -->

<details>
<summary><strong>View all 36 native model formats &amp; mechanistic interpretability suite</strong></summary>

- **36 Native Formats (Zero Python):** Safetensors (all 22 dtypes), GGUF (LE & BE, all 36 tensor types), legacy GGML, ONNX (`.onnx`, `.onnxtxt`, `.textproto`), ONNX Runtime (`.ort`), PyTorch (`.pt` / `.pth` / `.ckpt` / `.bin` + legacy `.tar`), TensorFlow SavedModel / GraphDef / Checkpoints, TFLite (all 23 types & 209 ops), Core ML (`.mlmodel` / `.mlpackage`), OpenVINO IR, ExecuTorch (`.pte` + XNNPACK / CoreML / Vulkan delegates), Keras 3 & HDF5 (v4 `EASB` / Zstd / Blosc / SZIP), Flax/JAX, Equinox, Orbax (OCDBT B-tree + Zarr v2/v3), CTranslate2, XGBoost, LightGBM, CatBoost (`.cbm` / JSON), scikit-learn, Caffe, Darknet, NCNN, MXNet, PaddlePaddle, MNN, MATLAB `.mat`, NumPy `.npy` / `.npz`, TorchServe `.mar`, and `.zip` / `.tar.*` archives. See [`native/README.md`](native/README.md#supported-formats) for the complete matrix.
- **Mechanistic Interpretability Views:** Live Generation Galaxy & Telemetry, Logit Lens, Attention & Head Analysis, Attribution, Activation Patching, Concept Steering, Circuits, Sparse Features (SAE), Experts Routing, Linear Probes, Neuron Biographies, Thought Timeline, Memorisation & Privacy, Red-Team Bench, and live typeset LaTeX **Math** equations verified numerically against the engine.

</details>

---

### 1,041+ Interactive Algorithms & Custom Catalogues

Learn, benchmark, and compare classic and modern computer science & biology algorithms with real execution traces.

| Domain Coverage | Interactive Capabilities |
| :--- | :--- |
| Sorting · Searching · Graphs · Dynamic Programming · Computational Geometry · String Matching · Cryptography · Compression · Numerical Methods · Machine Learning · Structural & Computational Biology | Step-by-step animated playback · Live operation counters (`comparisons`, `swaps`, `reads`, `writes`) · Head-to-head **Algorithm Races** · Empirical complexity curve fitting ($R^2$ vs. theoretical $O(\cdot)$) · 3-D visualisations · Binary-indexed `.algocat` custom algorithm catalogues |

---

### Bioinformatics, DeepMind AlphaFold DB & CellGemma Suite

ModelDive brings native computational biology, protein structure analysis, and single-cell perturbation modeling into the same offline desktop studio.

| Live CellGemma Perturbation Pipeline | DeepMind AlphaFold DB (`P04637`) 3-D pLDDT & Contact Map |
| :---: | :---: |
| ![Live CellGemma dark](docs/screenshots/live_cell_dark.jpg) | ![AlphaFold p53 3-D dark](docs/screenshots/bio_alphafold_dark.jpg) |

- **DeepMind AlphaFold DB, UniProtKB, RCSB PDB & InterPro** — Search proteins by gene or name on UniProt, fetch **AlphaFold predicted 3-D structures (`mmCIF`) + PAE matrices** and **experimental RCSB PDB structures** natively (local disk cache, honours offline mode), and overlay **InterPro** domain annotations.
- **Google DeepMind CellGemma (`google/cellgemma-e4b`)** — Auto-detects CellGemma checkpoints (Gemma 4 E4B backbone + extended HGNC gene vocabulary + optional Stage 2 `decoders/<dataset>/` `ExpressionDecoder` MLPs), builds structured single-cell prompts from presets or AnnData (`.h5ad`) cells, streams Stage 1 `+GENE` / `−GENE` residual perturbation shifts ($\text{Cell Response} - \text{Mean} = \text{Residual Response}$), and plots **Diff. Expression**, **Perturbation Effects**, **Obs. vs. Pred.** ($r / R^2$ when paired with a Stage 2 decoder or observed `.h5ad` baseline), and 3-D WebXR gene constellations.
- **Structural Analysis & 33 Traced Bio Algorithms** — Interactive 3-D **pLDDT confidence colouring** (Very High / Confident / Low / Very Low + IDR disorder warnings), **PAE rigid domain segmentation (Leiden graph clustering) & heatmap**, **TM-score / GDT-TS / RMSD / lDDT** structural superposition, **DSSP secondary structure & Ramachandran $(\phi,\psi)$**, **Relative Contact Order**, **3Di-inspired local-frame structural alphabet alignment**, **Kyte–Doolittle hydropathy & Bjellqvist isoelectric point**, **compact Turner 2004** nearest-neighbour RNA folding, and a built-in **ESM-2** protein language model runner.
- **Native Bio File Readers (Zero External Tools)** — `FASTA`, `FASTQ`, `SAM`, `BAM`, `CRAM v3.0 & v3.1` (rANS Nx16, Arithmetic, FQZcomp, `tok3`, `.crai` slice streaming), `VCF`, `BCF`, `GFF/GTF`, `BED`, `CSIv1` (`.csi` for $>512\text{ Mb}$ chromosomes), `PDB`, `mmCIF`, `Newick`, `AnnData` (`.h5ad`), and `mzML`.

---

### Convert, Quantise, Merge & Fine-Tune

Every job streams tensor-by-tensor so you can convert, quantise, or merge models **larger than system RAM**.

> [!TIP]
> **How to Convert & Quantise a Model in the GUI (`Convert → Quantise`):**
> 1. Click **`Browse…`** next to **Input** and pick any local `.gguf`, `.safetensors`, or model directory *(the **Output** path auto-fills alongside it)*.
> 2. Choose your target **Format** (`GGUF`, `MLX`, or `Hugging Face`) and **Preset** (e.g., `Q4_K_M`, `Q8_0`, `BF16`).
> 3. *(Optional)* Compute or attach an **Importance Matrix** (`.imatrix`) and add per-tensor regex overrides (e.g., `blk.*.ffn_down.weight → Q6_K`).
> 4. Inspect the live per-tensor size plan on the right, then click **Quantise**.

| Workflow | Supported Methods & Tools |
| :--- | :--- |
| **Quantisation & Rotation** | GGUF K-quants & I-quants + `imatrix`, GPTQ, AWQ, HQQ, EXL2, FP8 / NF4 / INT8, clean-room **QuIP# E8P** (2-bit lattice + algebraic Hadamard), **QuaRot** offline Hadamard rotation, and MLX export |
| **Merging & Surgery** | **Linear**, **SLERP**, **Task Arithmetic**, **TIES**, **DARE**, LoRA adapter baking, layer-slicing **Franken-models**, and KL / top-1 **Parity** verification against the base checkpoint |
| **Design, Train & Fine-Tune** | Visual architecture **Design & Canvas** (100+ blocks with live FLOP / RAM / KV-cache accounting), native training for MLPs / CNNs / LSTMs / GRUs / Decoders, **LoRA / QLoRA / DPO / SimPO / ORPO** fine-tuning, **Time Machine** drift inspection, and TensorBoard / W&B / MLflow run viewers |
| **Data Prep & 3-D Datasets** | Native **JSONL, CSV/TSV, Parquet, Arrow, Hugging Face Hub, and Kaggle** browser with profiling, cleaning pipelines, transforms, contamination checks (`n`-gram + Min-K%), and interactive **Datasets 3-D** point clouds |

---

### Connect AI Agents via MCP (1-Click Setup)

ModelDive ships a **native Model Context Protocol (MCP) server** exposing **550+ typed tools** — so **Claude Code**, **Antigravity**, **Codex**, **OpenCode**, **Cursor**, **VS Code**, and **Claude Desktop** can directly inspect tensors, run Logit Lens & Attention, steer/ablate neurons, compare or quantize models, query AlphaFold/PDB/ClinVar, and even drive the live 3-D / VR scene.

<p align="left">
  <a href="https://cursor.com/en/install-mcp?name=modeldive&config=eyJjb21tYW5kIjoibW9kZWxkaXZlIiwiYXJncyI6WyJtY3AiXX0=">
    <img src="https://img.shields.io/badge/Add%20to%20Cursor-1--Click%20MCP-000000?style=for-the-badge&logo=cursor&logoColor=white" alt="Add to Cursor">
  </a>
  <a href="https://insiders.vscode.dev/redirect/mcp/install?name=modeldive&config=%7B%22command%22%3A%22modeldive%22%2C%22args%22%3A%5B%22mcp%22%5D%7D">
    <img src="https://img.shields.io/badge/Add%20to%20VS%20Code-1--Click%20MCP-007ACC?style=for-the-badge&logo=visualstudiocode&logoColor=white" alt="Add to VS Code">
  </a>
  <a href="https://docs.anthropic.com/en/docs/claude-code/mcp">
    <img src="https://img.shields.io/badge/Claude%20Code-MCP%20Setup-D97757?style=for-the-badge&logo=anthropic&logoColor=white" alt="Claude Code MCP">
  </a>
  <a href="https://github.com/openai/codex">
    <img src="https://img.shields.io/badge/OpenAI%20Codex-MCP%20CLI-10A37F?style=for-the-badge&logo=openai&logoColor=white" alt="OpenAI Codex MCP">
  </a>
  <a href="https://opencode.ai/docs/mcp-servers">
    <img src="https://img.shields.io/badge/OpenCode-MCP%20Setup-14B8A6?style=for-the-badge&logoColor=white" alt="OpenCode MCP">
  </a>
</p>

| AI Client | Instant Setup (Copy-Paste or Direct Link) | Transport |
| :--- | :--- | :--- |
| **Cursor** | [**1-Click Install in Cursor →**](https://cursor.com/en/install-mcp?name=modeldive&config=eyJjb21tYW5kIjoibW9kZWxkaXZlIiwiYXJncyI6WyJtY3AiXX0=) *(or add to `~/.cursor/mcp.json`)* | `stdio` (`modeldive mcp`) |
| **Claude Code** | `claude mcp add modeldive -- modeldive mcp` *(or live window HTTP: `claude mcp add --transport http modeldive http://127.0.0.1:8765/mcp --header "Authorization: Bearer <TOKEN>"`)* | `stdio` or Streamable HTTP |
| **Antigravity** | Add `"modeldive": { "command": "modeldive", "args": ["mcp"] }` to `~/.gemini/antigravity/mcp_config.json` *(or copy ready-made config from **API & MCP Server → Clients** in ModelDive)* | `stdio` or Streamable HTTP |
| **Codex** | `codex mcp add modeldive -- modeldive mcp` *(or add `[mcp_servers.modeldive]` in `~/.codex/config.toml`)* | `stdio` (`modeldive mcp`) |
| **OpenCode** | `opencode mcp add modeldive --global -- modeldive mcp` *(or add `"modeldive": { "type": "local", "command": ["modeldive", "mcp"], "enabled": true }` under `mcp.servers` in `~/.config/opencode/opencode.json`)* | `stdio` or Streamable HTTP |
| **VS Code** | [**1-Click Install in VS Code →**](https://insiders.vscode.dev/redirect/mcp/install?name=modeldive&config=%7B%22command%22%3A%22modeldive%22%2C%22args%22%3A%5B%22mcp%22%5D%7D) | `stdio` (`modeldive mcp`) |
| **Claude Desktop** | Add `"modeldive"` to `claude_desktop_config.json` (ready to copy in **API & MCP Server → Clients**) | `stdio` (`modeldive mcp`) |

> **Live Window Mode (HTTP `/mcp`):** Open **Run → API & MCP Server** inside ModelDive, turn the local server on, and click **Clients** to get your exact pre-filled token commands + a live **1-Click Install in Cursor** button — so your coding agent sees the exact model, view, and VR scene open in your window!

---

### Local AI Assistant, OpenAI API, MCP & CLI

One unified catalog of **550+ typed capabilities** powers four interfaces simultaneously — with zero duplication:

| Surface | Endpoint / Entry | Best For |
| :--- | :--- | :--- |
| **Built-in Ask AI** | Topbar `✦ Ask AI` | Interactive Q&A grounded in the open model, view state, and screenshots. Works with an AI tool you already have, an API key, or a local model |
| **Local HTTP & OpenAI API** | `127.0.0.1:8765` (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/v1/call/*`, `/openapi.json`) | Drop-in OpenAI SDK compatibility + programmatic automation of every Studio view |
| **Native MCP Server** | `modeldive mcp` (`stdio`) or `/mcp` (Streamable HTTP) | Connecting Claude Desktop, Cursor, Antigravity, or any MCP client directly to ModelDive's tools with scoped bearer tokens & per-action approval |
| **Single-Binary CLI** | `modeldive <subcommand>` | Headless CI pipelines, JSON summaries, parity gates, quantisation, and bioinformatics queries |

**What the assistant can use to answer** (first-run setup, the assistant's panel, or **Settings → Assistant**):

- **An AI command-line tool you already have**, with your own sign-in and plan and no API key: Claude Code, Codex, Gemini CLI, Cursor, OpenCode, Antigravity, Muse Code, Qwen Code or GitHub Copilot CLI. ModelDive finds the ones on your computer. **Another tool** runs any command you write; put `{prompt}` where the question goes, or let the command read it from standard input.
- **An API key** for Anthropic, OpenAI, Google Gemini, OpenRouter, Groq, Mistral, DeepSeek, Together or Hugging Face, or any OpenAI-compatible address. Keys stay in your system's keychain.
- **This computer only**: Ollama, LM Studio, llama.cpp, or the model open in ModelDive.

**Tried for real** (macOS, 26 December 2026, ModelDive 0.4.15):

| Tool | Answers a question | Uses ModelDive's functions | Its own tools |
| :--- | :---: | :---: | :--- |
| **Claude Code** | ✅ | ✅ | Switched off |
| **Antigravity** (`agy`) | ✅ | ✅ | Refused: tried reading and writing files, running commands and searching the web |
| **Codex** | ✅ with a stand-in server | ✅ with a stand-in server | Refused: tried writing files and running commands |

For Codex, its real program ran, with a small server on the same computer in place of OpenAI's. An answer from an OpenAI model through it has not been confirmed yet. The other tools in the list follow their makers' documentation and have not been tried with a real account.

Your question and what is on screen go to the service you choose, and only when you ask. A command-line tool is used to write text only: it runs in an empty temporary folder, with its own tools switched off or limited where it has an option for that, and it is never told to skip its permission prompts. Anything that writes files, uses the network or changes settings in ModelDive still waits for your **Allow**.

<details>
<summary><strong>Examples: OpenAI API <code>curl</code> &amp; MCP client configuration</strong></summary>

**Call the local OpenAI-compatible server:**
```bash
# 1. Start the server on 127.0.0.1:8765 (every route needs a bearer token)
modeldive serve path/to/Qwen2.5-1.5B-Instruct 8765

# 2. Ask for a chat completion with curl or any OpenAI-compatible client.
#    `modeldive token` prints the app's own token; `modeldive token create NAME --scopes read,run`
#    makes a narrower one. (`serve --open-model-routes` lets local programs chat without a token.)
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Authorization: Bearer $(modeldive token)" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen2.5-1.5B-Instruct",
    "messages": [{"role": "user", "content": "Explain grouped-query attention in two sentences."}],
    "temperature": 0.7
  }'
```

**Connect ModelDive as an MCP server (`stdio`):**
```json
{
  "mcpServers": {
    "modeldive": {
      "command": "/path/to/modeldive",
      "args": ["mcp", "--model", "/path/to/model.gguf"]
    }
  }
}
```

</details>

---

### Internationalisation & Accessibility

- **25 Built-In Languages** — Full UI, tour, and inline guide localisation, including native **Right-to-Left (RTL)** layout mirroring for **Arabic (`ar`)**, **Hebrew (`he`)**, **Persian (`fa`)**, and **Urdu (`ur`)**.
- **WCAG AA Contrast & Keyboard-First UX** — Tuned Light, Dark, and High-Contrast themes ($\ge 4.5:1$ text contrast), Reduced-Motion support, native OS accessibility trees (macOS VoiceOver / Windows UI Automation / Linux AT-SPI2), Command Palette (`⌘K`), and self-contained offline HTML replay exports.

---

## Quick Start

### 1. Download Ready-to-Run Desktop App *(Recommended — Zero Setup)*

Download a prebuilt native desktop installer straight from [**GitHub Releases**](https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest) — **no Rust, no Python, and nothing else to set up** (on Linux, see the system libraries below). On your very first launch, ModelDive plays its animated intro, opens the personalised **4-step Setup Wizard** (Simple or Advanced layout), and offers the interactive in-app **Spotlight Tour** so you can explore right away.

<div align="center">

[![Download Latest Release](https://img.shields.io/badge/Download%20Latest%20Release-macOS%20%C2%B7%20Windows%20%C2%B7%20Linux-0d9488?style=for-the-badge&logo=github)](https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest)

</div>

| Platform | Ready-to-Run Package | Install & Launch |
| :--- | :--- | :--- |
| **macOS** *(Apple Silicon & Intel)* | `ModelDive-*-macos-universal.dmg` | Open the `.dmg`, drag **ModelDive.app** to **Applications**, and open it. |
| **Windows** *(64-bit Installer)* | `ModelDive-*-windows-x64.msi` | Double-click to install with Start Menu shortcut & model file associations. |
| **Windows** *(Portable)* | `ModelDive-*-windows-x64.zip` | Unzip anywhere and double-click `modeldive.exe`. |
| **Linux** *(Any Distro)* | `ModelDive-*-x86_64.AppImage` | Right-click the file → **Properties** → allow it to run as a program, then double-click it. |
| **Linux** *(Debian / Ubuntu)* | `modeldive_*_amd64.deb` | Double-click to open it in your software installer, then **Install**. |
| **Linux** *(Standalone CLI / Tarball)* | `ModelDive-*-linux-x86_64.tar.gz` | Extract and run `./modeldive`. |

- **Package managers:** Ready-to-use **Homebrew Cask** ([`native/packaging/homebrew/modeldive.rb`](native/packaging/homebrew/modeldive.rb)) and **Winget manifests** ([`native/packaging/winget/`](native/packaging/winget/)) are templates in this repository; use the stamped copies attached to [each release](https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest), which carry the real version and SHA-256 checksums.
- **In-app updates:** Open **About → Check for updates** anytime (or let the quiet once-a-day update check notify you in the top bar) to download the latest installer; ModelDive checks the release's Ed25519 signature and the file's SHA-256 before installing.

<details>
<summary><strong>First launch on macOS, Windows &amp; Linux, and how to verify a download</strong></summary>

- **macOS:** The release `.dmg` and app are signed with an Apple Developer ID and notarized by Apple, so they open normally. If macOS says the app is damaged or from an unidentified developer, do not work around it: delete the file and download it again from [GitHub Releases](https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest). *(An app you build yourself is not notarized; it opens on the Mac that built it.)*
- **Windows:** The installer and `.exe` do not have an Authenticode signature yet, so Microsoft Defender SmartScreen may show an unrecognised-publisher banner. Check the SHA-256 first, then click **More info → Run anyway**.
- **Linux:** Needs glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and later), plus `curl` and `openssl`. The `.deb` pulls in what it needs; the AppImage and tarball use what is installed.
- **Verify a download:** Every release includes `SHA256SUMS.txt`, and `SHA256SUMS.txt.sig`, its Ed25519 signature. The public key is [`RELEASE_ED25519.pub`](RELEASE_ED25519.pub). The first command needs OpenSSL 3 (on macOS: `brew install openssl`, the built-in LibreSSL cannot check Ed25519):
  ```bash
  openssl pkeyutl -verify -pubin -inkey RELEASE_ED25519.pub -rawin -in SHA256SUMS.txt -sigfile SHA256SUMS.txt.sig
  sha256sum --ignore-missing -c SHA256SUMS.txt   # macOS: shasum -a 256 --ignore-missing -c SHA256SUMS.txt
  ```

</details>

---

### 2. Build from Source *(Optional)*

All you need is a stable **Rust toolchain** ([rustup.rs](https://rustup.rs)) — no external crates, no Python runtime, and no network downloads required to compile.

```bash
git clone https://github.com/AbdullahAfifyKhalil/ModelDive.git
cd ModelDive/native
cargo build --release
```

| OS | Extra Build Prerequisites |
| :--- | :--- |
| **macOS** *(Apple Silicon & Intel)* | None (uses Xcode Command Line Tools + system frameworks) |
| **Windows** *(x86\_64 MSVC)* | None (uses standard MSVC + Win32 / DirectWrite / Media Foundation) |
| **Linux** *(x86\_64 & ARM64)* | X11 & XKB dev headers at compile time: `sudo apt-get install libx11-dev libxkbcommon-dev` *(Debian/Ubuntu)* or `sudo dnf install libX11-devel libxkbcommon-devel` *(Fedora)* — Wayland, FreeType, HarfBuzz, fontconfig, D-Bus, OpenSSL, and audio libs are loaded dynamically at runtime |

### 3. Practical Cookbook Examples

#### Launch Desktop Studio & Inspect Models
```bash
# Open the desktop Studio (starts with Setup Wizard & Spotlight Tour on first launch)
./target/release/modeldive

# Open a local checkpoint, safetensors folder, or Hugging Face repo directly
./target/release/modeldive path/to/model.gguf
./target/release/modeldive path/to/Qwen2.5-1.5B-Instruct

# Fast terminal inspection (structured JSON & HTML trust reports)
./target/release/modeldive summary path/to/model
./target/release/modeldive health path/to/model
./target/release/modeldive diff model_a model_b
./target/release/modeldive trust path/to/model report report.html
```

#### Quantise, Verify Parity & Merge
```bash
# Quantise a Safetensors or GGUF model to Q4_K_M with an optional importance matrix
# (exports refuse to write onto the file they read, so the original is safe)
./target/release/modeldive imatrix path/to/model.gguf model.imatrix text_file=calibration.txt
./target/release/modeldive quantize path/to/model model-q4km.gguf Q4_K_M imatrix=model.imatrix

# Verify KL-divergence and top-1 agreement against the unquantised base checkpoint
./target/release/modeldive parity path/to/model model-q4km.gguf kl_tol=0.1 top1_min=0.85

# Quantise to Hugging Face format (GPTQ, AWQ, HQQ, EXL2, QuIP#, FP8, NF4, INT8)
./target/release/modeldive hfquant path/to/model out_dir awq bits=4 group_size=128
```

#### Local OpenAI Server, MCP & Scriptable Capabilities
```bash
# Start OpenAI-compatible API + /v1 capability routes + Streamable HTTP /mcp on 127.0.0.1
./target/release/modeldive serve path/to/model 8765

# Start MCP over stdio for desktop AI clients
./target/release/modeldive mcp --model path/to/model

# List and invoke any of the 550+ typed capabilities from the shell
./target/release/modeldive capabilities
./target/release/modeldive call view.logit_lens.run --model path/to/model \
  --json '{"prompt":"The capital of France is"}'
```

#### Bioinformatics, DeepMind AlphaFold DB & CellGemma
```bash
# Search UniProt, compare AlphaFold p53 against experimental PDB 1TUP, or inspect Ubiquitin
./target/release/modeldive bio uniprot TP53
./target/release/modeldive bio alphafold P04637 compare=1TUP
./target/release/modeldive bio pdb 1UBQ

# Run Google DeepMind CellGemma single-cell perturbation analysis natively
./target/release/modeldive bio cellgemma path/to/cellgemma-e4b \
  context=cell_lines kind=chemical perturbation=Imatinib
```

### 4. Run Checks & Tests

```bash
# Release build (warnings as errors), 1,000+ workspace tests, clippy, and cross-target checks
scripts/check_all.sh
```

---

## Architecture

ModelDive's native workspace is composed of **six clean, zero-dependency Rust crates** stacked cleanly from file I/O up to the single desktop + headless binary:

```mermaid
flowchart TB
    CLI["cli — Single modeldive binary (GUI · Serve · MCP · CLI)"]
    STUDIO["studio — 96 Views · Simple/Advanced · 3-D/WebXR · 1,041+ Algos · 550+ Capabilities · 25 Languages"]
    UI["ui — 2-D/3-D Renderer · LaTeX Math · RTL Layout · Native OS FFI"]
    ENGINE["engine — 13 Runners · Tokenizers · LoRA/DPO · Quantisation · Interp Hooks"]
    ANALYSIS["analysis — Streaming Stats · SVD/Spectral · PCA / t-SNE / UMAP · Metrics"]
    CORE["core — 36 Model Formats · Bio Formats · Parquet/Arrow · Codecs · JSON/HTTP"]

    CLI --> STUDIO
    STUDIO --> UI
    STUDIO --> ENGINE
    STUDIO --> ANALYSIS
    ENGINE --> ANALYSIS
    ENGINE --> CORE
    ANALYSIS --> CORE

    UI -.-> MAC["macOS: AppKit · Metal · CoreText · Accelerate"]
    UI -.-> WIN["Windows: Win32 · DirectWrite · WIC · Media Foundation · Credential Manager"]
    UI -.-> LIN["Linux: Wayland / X11 · HarfBuzz / FreeType · XDG Portal · Secret Service"]
```

| Crate | Path | Responsibility |
| :--- | :--- | :--- |
| **`core`** | `native/crates/core` | 36 model format readers, bioinformatics readers (`SAM`/`BAM`/`CRAM`/`PDB`/`VCF`/Turner 2004), Parquet/Arrow containers, codecs, algebraic Hadamard & E8P, JSON & TLS/HTTP |
| **`analysis`** | `native/crates/analysis` | Streaming statistics, spectral/SVD decomposition, linear algebra, PCA / t-SNE / UMAP projections, calibration & evaluation metrics |
| **`engine`** | `native/crates/engine` | Inference runners (13 model kinds), tokenizers, native training & LoRA/QLoRA/DPO/SimPO/ORPO fine-tuning, GGUF/GPTQ/AWQ/HQQ/EXL2/QuIP# quantisation, merging, and interpretability hooks |
| **`ui`** | `native/crates/ui` | Zero-dependency 2-D/3-D software + GPU renderer, LaTeX math typesetter, OS window/font/accessibility FFI, Light/Dark themes, native RTL layout engine |
| **`studio`** | `native/crates/studio` | 96 live views, Simple/Advanced layout, 5-step Onboarding Wizard, interactive Spotlight Tour, animated Learning Path, GitHub Releases updater, 1,041+ algorithms, 3-D World & WebXR server, HTTP/OpenAI + MCP server, 25 language tables |
| **`cli`** | `native/crates/cli` | Single `modeldive` executable powering desktop launch, headless inspection, `serve`, `mcp`, `bio`, `quantize`, `finetune`, and `snapshot` |

<details>
<summary><strong>Explore full repository directory layout</strong></summary>

```text
ModelDive/
├── assets/             # Banner, app icon & branding
├── docs/               # Documentation index, production notes, Retina screenshots
├── native/
│   ├── crates/
│   │   ├── core/       # Formats, bioinformatics, datasets, codecs, HTTP
│   │   ├── analysis/   # Stats, spectral/SVD, projections, metrics
│   │   ├── engine/     # Inference, training, quantisation, merging, interp hooks
│   │   ├── ui/         # Renderer, LaTeX math, OS FFI, themes, RTL
│   │   ├── studio/     # 96 views, Tour, 3-D/WebXR, algorithms, API/MCP, 25 languages
│   │   └── cli/        # Unified `modeldive` binary
│   ├── packaging/      # macOS .app/.dmg, Windows .zip/.msi, Linux .deb/AppImage
│   └── ARCHITECTURE.md # Contributor crate map and extension guides
└── scripts/            # Local CI runner (check_all.sh) and README table generator
```

</details>

---

## Contribute & Good First Issues

Contributions are warmly welcome! Because ModelDive has **zero external Rust crates**, you can clone, compile, and hack immediately without wrestling dependency trees.

| Area | Where to Start |
| :--- | :--- |
| **New model formats & families** | Add a reader in `native/crates/core/src/readers/` or a family spec in `native/crates/engine/src/family/` |
| **ONNX / graph operators & kernels** | Extend `native/crates/engine/src/graph/` with numerical parity tests |
| **Interactive algorithms** | Add step-by-step traced visualisations to the Algorithms lab in `native/crates/studio/src/` |
| **Translations (25+ languages)** | Add or refine a `.tsv` table in `native/crates/studio/assets/lang/` *(keep `{}` placeholders intact)* |
| **Linux & Windows hands-on testing** | Report platform quirks, packaging feedback, or Wayland / DirectWrite improvements |

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`native/ARCHITECTURE.md`](native/ARCHITECTURE.md) before opening a pull request.

---

## Sponsor this developer

ModelDive is built by **[Afify Enterprises](https://afify.co)** as **100% free, MIT-licensed, offline-first** software with zero telemetry and zero paywalls.

If ModelDive has helped your work and you would like to say thank you, optional **[one-time](https://github.com/sponsors/AbdullahAfifyKhalil?frequency=one-time)** or **[monthly](https://github.com/sponsors/AbdullahAfifyKhalil)** sponsorship is open on GitHub Sponsors — completely voluntary, with no perks, obligations, or promises attached.

<div align="center">

[![One-Time Support](https://img.shields.io/badge/One--Time%20Support-%E2%9D%A4%20No%20Subscription-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/AbdullahAfifyKhalil?frequency=one-time)
[![Monthly Sponsor](https://img.shields.io/badge/Monthly%20Sponsor-GitHub%20Sponsors-db2777?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/AbdullahAfifyKhalil)

</div>

See [`SPONSORS.md`](SPONSORS.md) for details.

---

## About Us

ModelDive is built by **[Afify Enterprises](https://afify.co)** (*software · hardware · media*), led by **Abdullah Afify** ([@AbdullahAfifyKhalil](https://github.com/AbdullahAfifyKhalil)).

In our pursuit to build our own models under **[The Afify LLM Project](https://afify.co/afify-llm)**, we needed a real microscope to open existing models, read their architectures, and help us design and verify our own without black boxes. Once we forged ModelDive, we decided to give it to the entire world under the MIT License.

| Resource | Link |
| :--- | :--- |
| **ModelDive Product Page** | [**afify.co/modeldive**](https://afify.co/modeldive) — interactive Live simulator, full gallery, architecture explorer & origin story |
| **The Afify LLM Project** | [**afify.co/afify-llm**](https://afify.co/afify-llm) — the multimedia model research initiative that gave birth to ModelDive |
| **Afify Enterprises & Open Source** | [**afify.co**](https://afify.co) · [**Egy-Names**](https://afify.co/egy-names) |

---

## Licence

ModelDive is 100% open-source software licensed under the **MIT License** — see [`LICENSE`](LICENSE).

Created and maintained by **[Afify Enterprises](https://afify.co)** / **Abdullah Afify** ([@AbdullahAfifyKhalil](https://github.com/AbdullahAfifyKhalil)).
