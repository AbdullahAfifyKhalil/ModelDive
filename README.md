<div align="center">

<img src="assets/banner.jpg" alt="ModelDive: zero-dependency AI and biology studio" width="100%" />

<br />

<img src="assets/logo.png" alt="ModelDive logo" width="112" />

# ModelDive

**Open any AI model, watch it think, take it apart, change it and teach it.**<br />
One native app, on your own computer. No Python, no cloud, no telemetry.

<p>
<a href="https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest"><img src="https://img.shields.io/github/v/release/AbdullahAfifyKhalil/ModelDive?label=Download&color=0d9488&logo=github&style=for-the-badge" alt="Download ModelDive" /></a>
<a href="https://afify.co/modeldive"><img src="https://img.shields.io/badge/Website-afify.co%2Fmodeldive-17191c?style=for-the-badge" alt="afify.co/modeldive" /></a>
<a href="https://github.com/sponsors/AbdullahAfifyKhalil?frequency=one-time"><img src="https://img.shields.io/badge/Sponsor%20This%20Developer-%E2%9D%A4-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor this developer" /></a>
</p>

[![CI](https://github.com/AbdullahAfifyKhalil/ModelDive/actions/workflows/native.yml/badge.svg)](https://github.com/AbdullahAfifyKhalil/ModelDive/actions/workflows/native.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Platforms](https://img.shields.io/badge/macOS%20%C2%B7%20Windows%20%C2%B7%20Linux-lightgrey.svg)
![Headset](https://img.shields.io/badge/VR%20%2F%20AR-WebXR-6366f1.svg)
[![Zero external crates](https://img.shields.io/badge/Rust-zero%20external%20crates-orange.svg)](native/Cargo.lock)
![Languages](https://img.shields.io/badge/25%20languages-right--to--left%20included-0f766e.svg)

[Install](#install) · [What it does](#what-it-does) · [Headset](#walk-into-a-model-in-vr-or-ar) · [Learn](#learn-ai-from-zero) · [Bioinformatics](#bioinformatics) · [AI agents](#connect-your-ai-agent-mcp) · [API and CLI](#api-and-command-line) · [Formats](#formats-and-models) · [Contribute](#contribute)

</div>

![A language model writing, with its layers, probabilities and attention](docs/screenshots/live_dark.jpg)

<p align="center"><em>Qwen2.5-1.5B writing an answer. Every number on the screen comes from the run.</em></p>

## What it does

| | |
| :---: | :---: |
| ![Mindbreaker](docs/screenshots/mindbreaker_dark.jpg) | ![3-D world](docs/screenshots/world3d_dark.jpg) |
| **[Mindbreaker](#mindbreaker)**<br />Take a model apart by hand, change it, teach it | **3-D world**<br />Walk from what a model reads to its answer |
| ![A lesson](docs/screenshots/course_light.jpg) | ![A ribosome building a protein](docs/screenshots/bio_life_dark.jpg) |
| **[Start here](#learn-ai-from-zero)**<br />AI from zero, in short moving lessons | **[Bioinformatics](#bioinformatics)**<br />DNA, RNA and proteins at work |
| ![An algorithm](docs/screenshots/algorithms_light.jpg) | ![Datasets in 3-D](docs/screenshots/data3d_dark.jpg) |
| **1,041 algorithms**<br />Step by step, on your own input | **Datasets in 3-D**<br />Every row is a point beside the rows like it |

**Eight engines, all written for this app:**

| Engine | What it does |
| :--- | :--- |
| **Reading** | Opens 36 model formats, looks at any weight, and never runs code hidden in a file. |
| **Running** | Text, pictures, sound, tables, graphs, forecasts, games and biology, on your processor or graphics card. |
| **Training** | From nothing, by fine-tuning (LoRA, QLoRA, DPO, SimPO, ORPO), or by teaching any kind of model in Mindbreaker. |
| **Editing** | Move, silence or change any part of any model, down to one number. |
| **Converting** | Makes models smaller (GGUF, GPTQ, AWQ, HQQ, EXL2, QuIP#, MLX), merges them and adds adapters. |
| **Analysing** | Shows what an answer relies on, how healthy the weights are and how good the model is. |
| **3-D** | Every model at work in 3-D, on the screen or in a headset. |
| **Pipelines** | Connects models, data and tools into one flow with blocks you drag. |

## What's new in v0.7.0

- **Every page drawn again.** The picture leads, one sentence stands under it, and the details are a hover away.
- **Every page flat or in space**: one 2-D | 3-D switch in the top bar.
- **Twenty-two processes of life, live**: from DNA replication and CRISPR to sequencing and genome assembly, on a sequence you type.
- **A better headset**: go up, down and right to the weights, a board of buttons that explains itself, an assistant that knows what you point at, and thin translucent connections.
- **25 languages, read again line by line**, and yours can be added with [one file](docs/translating.md).

Everything that changed, in every version: [`CHANGELOG.md`](CHANGELOG.md).

## Install

| System | File from the [latest release](https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest) | How |
| :--- | :--- | :--- |
| **macOS** (Apple Silicon and Intel) | `ModelDive-*-macos-universal.dmg` | Open it and drag **ModelDive** to **Applications**. |
| **Windows** (64-bit) | `ModelDive-*-windows-x64.msi` | Double-click. Or unzip the portable `.zip` anywhere. |
| **Linux** (any distribution) | `ModelDive-*-x86_64.AppImage` | **Properties** → allow it to run as a program, then double-click. |
| **Debian and Ubuntu** | `modeldive_*_amd64.deb` | Double-click, then **Install**. |

Nothing else to set up. The first start asks what you want to do, then shows you around on the real controls. A small demo model comes with the app, so you can try everything offline. Updates are one press, and are checked against a signature before they install.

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

## Mindbreaker

Open a model and it stands on a table in 3-D, in pieces you can hold.

- **Drag and drop**: move a block, swap two, double one, take one out, or put in a block from another model. In a headset you do it with your hands.
- **Everything can be changed**: a block, a tensor, a row, a column or a single number. Turn it up or down, add noise, prune it, or steer a behaviour you describe with your own examples.
- **Every kind of model**: text, pictures, sound, tables, graphs, forecasts, recommenders and game players.
- **Before and after, side by side**: both models answer the same question and are measured on the same data.
- **Teach it with your data**: what it learns is kept only if it does better on examples it was not taught.
- **Your file never changes**, until you save a new model or a small recipe that makes the same changes again.

## Walk into a model, in VR or AR

| | |
| :---: | :---: |
| ![The entrance: four worlds](docs/screenshots/vr_hall.jpg) | ![A language model writing](docs/screenshots/vr_model.jpg) |
| ![A network reading a digit](docs/screenshots/vr_network.jpg) | ![Inside a layer](docs/screenshots/vr_inside.jpg) |

<p align="center"><em>The headset page, drawn in a WebXR simulator.</em></p>

1. Press **Turn on with Wi-Fi** in the app.
2. Open the link in the headset's browser and type the six digits.
3. Enter VR, or AR in your own room. There is nothing to install on the headset, and the models run on your computer.

Point, pull, grab, resize and **Dive** with hands or controllers. Pick a part up, look inside it, change what goes in, and ask the assistant what you are looking at. Tested on a real Meta Quest 3S; Apple Vision Pro in its simulator only; other WebXR headsets have not been tried.

## Learn AI from zero

- **238 short lessons** in nine levels, for someone who has never heard of a token. Each has moving pictures, a voice, something to move by hand and a question.
- **Code lab**: write Python and run it inside the app, with 40 checked exercises and errors explained in plain words.
- **Thirteen guided projects** with the real tools, from cleaning a table to training, testing and serving a model of your own.
- **"Why?" beside every page** opens the idea behind what you see.
- **85 ready models** from Hugging Face, checked and grouped by what they do. One press to use one.

## Bioinformatics

| | |
| :---: | :---: |
| ![A protein from AlphaFold DB](docs/screenshots/bio_alphafold_dark.jpg) | ![CRISPR-Cas9 on a stretch of DNA](docs/screenshots/bio_crispr_dark.jpg) |
| **Protein structures** from AlphaFold DB and the PDB | **CRISPR-Cas9**, one of the live processes |

- **Twenty-two live processes** in the cell, in the lab and with the data: replication, transcription, splicing, translation, folding, CRISPR, PCR, sequencing, assembly, variant calling and more.
- **Structures**: AlphaFold DB, RCSB PDB, UniProt and InterPro; confidence, domains, contacts, TM-score, lDDT and RMSD, secondary structure and RNA folding.
- **Models**: ESM-2 runs inside the app, and there is a page for Google DeepMind's CellGemma (a 15.6 GB model you download yourself).
- **Files, with no other tool**: FASTA, FASTQ, SAM, BAM, CRAM 3.0 and 3.1, VCF, BCF, GFF/GTF, BED, PDB, mmCIF, Newick, AnnData and mzML.

## Connect your AI agent (MCP)

ModelDive gives your coding agent **690+ typed tools**: it can open a model, run it, look inside, convert it and read the result. Anything that writes files, uses the network or changes settings waits for your **Allow**.

| Client | Setup |
| :--- | :--- |
| **Cursor** | [**1-Click Install in Cursor →**](https://cursor.com/en/install-mcp?name=modeldive&config=eyJjb21tYW5kIjoibW9kZWxkaXZlIiwiYXJncyI6WyJtY3AiXX0=) *(or add to `~/.cursor/mcp.json`)* |
| **Claude Code** | `claude mcp add modeldive -- modeldive mcp` *(or live window HTTP: `claude mcp add --transport http modeldive http://127.0.0.1:8765/mcp --header "Authorization: Bearer <TOKEN>"`)* |
| **Antigravity** | Add `"modeldive": { "command": "modeldive", "args": ["mcp"] }` to `~/.gemini/antigravity/mcp_config.json` *(or copy ready-made config from **API & MCP Server → Clients** in ModelDive)* |
| **Codex** | `codex mcp add modeldive -- modeldive mcp` *(or add `[mcp_servers.modeldive]` in `~/.codex/config.toml`)* |
| **OpenCode** | `opencode mcp add modeldive --global -- modeldive mcp` *(or add `"modeldive": { "type": "local", "command": ["modeldive", "mcp"], "enabled": true }` under `mcp.servers` in `~/.config/opencode/opencode.json`)* |
| **VS Code** | [**1-Click Install in VS Code →**](https://insiders.vscode.dev/redirect/mcp/install?name=modeldive&config=%7B%22command%22%3A%22modeldive%22%2C%22args%22%3A%5B%22mcp%22%5D%7D) |
| **Claude Desktop** | Add `"modeldive"` to `claude_desktop_config.json` (ready to copy in **API & MCP Server → Clients**) |

To let the agent see the model and the page you have open, turn on **Run → API & MCP Server** in the app and press **Clients**: the commands there carry your address and token.

**The assistant inside the app** answers about what is on your screen. It works with an AI command-line tool you already have (Claude Code, Codex, Gemini CLI, Cursor, OpenCode, Antigravity and others), an API key kept in your system's keychain, or a model on this computer (Ollama, LM Studio, llama.cpp, or the one open in ModelDive). Claude Code and Antigravity were tried with real accounts; the others follow their makers' documentation.

## API and command line

| Surface | Where | For |
| :--- | :--- | :--- |
| **OpenAI-compatible server** | `http://127.0.0.1:8765/v1` | Your programs, with the OpenAI SDK |
| **Everything else over HTTP** | `/v1/call/*`, `/openapi.json` | Driving any page of the app |
| **MCP** | `modeldive mcp`, or `/mcp` | AI agents |
| **Command line** | `modeldive <command>` | Scripts and CI |

Guide: [`native/docs/api_guide.md`](native/docs/api_guide.md). Every capability: [`native/docs/api.md`](native/docs/api.md).

<details>
<summary><strong>Examples: chat with curl, and MCP by hand</strong></summary>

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

<details>
<summary><strong>Examples: inspect, quantise, merge, serve and biology from the terminal</strong></summary>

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

# List and invoke any of the 690+ typed capabilities from the shell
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

</details>

## Formats and models

**36 formats**, read without Python: safetensors, GGUF and GGML, ONNX and ORT, PyTorch, TensorFlow, TFLite, Keras and HDF5, Core ML, OpenVINO, ExecuTorch, Flax, Equinox and Orbax, CTranslate2, XGBoost, LightGBM, CatBoost, scikit-learn, Caffe, Darknet, NCNN, MXNet, PaddlePaddle, MNN, MATLAB, NumPy, and archives of them. [The whole table](native/README.md#supported-formats).

**13 kinds of model run**: language models (100+ families), translation, speech recognition, text encoders, picture encoders, general networks, speech synthesis, image generation, game players, forecasters, graph networks, generators and recommenders. [What runs each kind](native/README.md#model-kinds-that-run).

<!-- upstream-badge:start -->
[![Upstream entries recognised](https://img.shields.io/badge/Upstream%20Entries%20Recognised-2%2C014%20of%202%2C014-0891b2.svg)](#formats-and-models)
<!-- upstream-badge:end -->

<details>
<summary><strong>Recognised is not the same as runnable: the exact counts</strong></summary>

ModelDive follows the lists that the upstream projects publish. *Recognised* means the file opens, the type is named, and its tensors and settings can be inspected. The last three columns say whether that type's family runs today:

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

</details>

## More pictures

| | |
| :---: | :---: |
| ![Home](docs/screenshots/home_light.jpg) | ![Home, dark](docs/screenshots/home_dark.jpg) |
| **Home, Simple** | **Home, Advanced** |
| ![Overview](docs/screenshots/overview_dark.jpg) | ![What each layer guesses](docs/screenshots/inside_light.jpg) |
| **Overview** | **Logit lens**: what each layer would answer |
| ![Equations](docs/screenshots/math_dark.jpg) | ![Convert](docs/screenshots/convert_dark.jpg) |
| **Math**: the equations with the run's numbers | **Convert**: smaller models, with the plan in view |
| ![First start](docs/screenshots/onboarding_light.jpg) | ![In Arabic](docs/screenshots/overview_ar_light.jpg) |
| **First start** | **In Arabic**, right to left |

## Private and safe

- Nothing leaves your computer unless you ask for it. The one exception is a check for updates once a day, which Settings turns off.
- A PyTorch file is scanned, never executed. The local server listens on this computer only and needs a token.
- No third-party Rust crates: [`Cargo.lock`](native/Cargo.lock) lists only ModelDive's own six. Like any desktop app it uses what the system provides; on Linux that is glibc 2.35 or newer, the usual window and font libraries, `curl` and `openssl`.
- Text contrast of WCAG AA, reduced motion, keyboard use throughout, and VoiceOver, Windows UI Automation and Linux AT-SPI2.

Report a security problem: [`SECURITY.md`](SECURITY.md).

## Tested on real machines

CI tests every change on Linux and compiles it for macOS and Windows; releases run the tests on all three. These were also used by hand during development, not again for every release:

| Environment | Hardware Tested | Status |
| :--- | :--- | :--- |
| **macOS** | Physical Apple Silicon Mac: Accelerate AMX + NEON by default, Metal MPS for long F32 batches (512+ tokens); `MODELDIVE_METAL_WEIGHTS=1` turns on the resident Metal kernels (`F32/F16/BF16/Q8_0/Q4_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS`) + notarized universal `.dmg` | Tested by hand |
| **Windows 11** | Physical Intel Core i5-1334U + Iris Xe + Win32/DirectWrite (60 FPS, 39 MB RSS) + live UI Automation tree | Tested by hand |
| **Linux Desktop** | Physical Ubuntu 24.04.1 LTS + Native Wayland (78 ms first frame) + X11 + live AT-SPI2 | Tested by hand |
| **NVIDIA CUDA** | Real NVIDIA Tesla T4 (15 GB VRAM, CUDA 13) + `CUDA cuBLAS + AVX2/FMA` + persistent VRAM `ResidentBuf` + LAPACK `dsyevd_` | Tested by hand |
| **Meta Quest 3S (VR/AR)** | Physical Meta Quest 3S (Meta Quest Browser WebXR over local HTTPS + keypad pairing with a 6-digit code & live 3-D sync) | Tested by hand during development; other WebXR headsets use the same standard page but have not been tried |

## Build it yourself

You need a stable [Rust](https://rustup.rs) toolchain and nothing else.

```bash
git clone https://github.com/AbdullahAfifyKhalil/ModelDive.git
cd ModelDive/native
cargo build --release
./target/release/modeldive
```

| OS | Extra Build Prerequisites |
| :--- | :--- |
| **macOS** *(Apple Silicon & Intel)* | None (uses Xcode Command Line Tools + system frameworks) |
| **Windows** *(x86\_64 MSVC)* | None (uses standard MSVC + Win32 / DirectWrite / Media Foundation) |
| **Linux** *(x86\_64 & ARM64)* | X11 & XKB dev headers at compile time: `sudo apt-get install libx11-dev libxkbcommon-dev` *(Debian/Ubuntu)* or `sudo dnf install libX11-devel libxkbcommon-devel` *(Fedora)* — Wayland, FreeType, HarfBuzz, fontconfig, D-Bus, OpenSSL, and audio libs are loaded dynamically at runtime |

`scripts/check_all.sh` runs every check: warnings, tests, lints and the other systems.

<details>
<summary><strong>How the code is laid out</strong></summary>

```mermaid
flowchart TB
    CLI["cli — Single modeldive binary (GUI · Serve · MCP · CLI)"]
    STUDIO["studio — 96 Views · Simple/Advanced · 3-D/WebXR · 1,041+ Algos · 690+ Capabilities · 25 Languages"]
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

| Crate | What it holds |
| :--- | :--- |
| **`core`** | Readers for model, biology and data files, codecs, JSON, HTTP |
| **`analysis`** | Statistics, spectra, projections, metrics, the processes of life |
| **`engine`** | Running, training, quantising, merging, looking inside |
| **`ui`** | 2-D and 3-D drawing, text, equations, windows, accessibility |
| **`studio`** | The 96 pages, the headset, the API and MCP servers, the languages |
| **`cli`** | The one `modeldive` program |

More in [`native/ARCHITECTURE.md`](native/ARCHITECTURE.md) and [`docs/`](docs/README.md).

</details>

## Contribute

There are no dependencies to fight with: clone it, build it, change it.

| What | Where to start |
| :--- | :--- |
| **Your language** | One file, no code: [`docs/translating.md`](docs/translating.md) |
| **The headset** | Plain JavaScript, no build step: [`docs/headset.md`](docs/headset.md) |
| **A model format or family** | `native/crates/core/src/readers/`, `native/crates/engine/src/family/` |
| **A process of life** | One file in `native/crates/analysis/src/life/` |
| **Windows and Linux** | Try it on your machine and tell us what is wrong |

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) first.

## Sponsor this developer

ModelDive is free, with no paid parts. If it helped you and you want to say thank you, there is a [one-time](https://github.com/sponsors/AbdullahAfifyKhalil?frequency=one-time) and a [monthly](https://github.com/sponsors/AbdullahAfifyKhalil) way on GitHub Sponsors. It is voluntary, and nothing is promised in return. [More](SPONSORS.md).

## About

ModelDive is made by **[Afify Enterprises](https://afify.co)**, led by **Abdullah Afify** ([@AbdullahAfifyKhalil](https://github.com/AbdullahAfifyKhalil)). We needed a microscope for models while building our own in **[The Afify LLM Project](https://afify.co/afify-llm)**, and gave it to everyone.

[MIT License](LICENSE).
