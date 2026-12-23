<div align="center">
  <img src="../assets/logo.png" alt="ModelDive Logo" width="96" />
</div>

# ModelDive (Native App)

**[afify.co/modeldive](https://afify.co/modeldive)** — interactive Live simulator, gallery, architecture explorer, and origin story from **[Afify Enterprises](https://afify.co)** (born from **[The Afify LLM Project](https://afify.co/afify-llm)**).

Look inside any machine-learning model: open it, inspect its structure and weight distributions,
run it, step through its live equations and 3-D internals, evaluate it, quantise or merge it,
fine-tune it, explore 1,041+ interactive algorithms and bioinformatics files, and drive every
feature from an HTTP API, an MCP client, or the command line.

ModelDive is a single native program written in Rust with **no external crates**: the model
readers, bioinformatics parsers, numerical kernels, UI toolkit, 3-D renderer, LaTeX math engine,
text shaping, HTTP/OpenAI server, and MCP server are all in this repository. It runs on macOS,
Windows, and Linux, works fully offline, and sends nothing anywhere unless you explicitly ask it to
(Hugging Face Hub, Kaggle, or a configured assistant provider). There is no telemetry.

> Platform status: macOS is the primary, fully tested platform. Windows and Linux compile and are
> verified in CI, and welcome hands-on community testing.

## Screenshots

| | |
|---|---|
| ![Home Simple, light](../docs/screenshots/home_light.jpg) | ![Home Advanced, dark](../docs/screenshots/home_dark.jpg) |
| ![Personalised Onboarding Wizard](../docs/screenshots/onboarding_light.jpg) | ![Interactive Spotlight Tour](../docs/screenshots/tour_spotlight_dark.jpg) |
| ![Overview, dark](../docs/screenshots/overview_dark.jpg) | ![Overview, light](../docs/screenshots/overview_light.jpg) |
| ![Live, dark](../docs/screenshots/live_dark.jpg) | ![Logit lens, light](../docs/screenshots/inside_light.jpg) |
| ![Live CellGemma, dark](../docs/screenshots/live_cell_dark.jpg) | ![DeepMind AlphaFold DB p53, dark](../docs/screenshots/bio_alphafold_dark.jpg) |
| ![3-D world, dark](../docs/screenshots/world3d_dark.jpg) | ![Math formulas, dark](../docs/screenshots/math_dark.jpg) |
| ![Algorithms, light](../docs/screenshots/algorithms_light.jpg) | ![Bioinformatics 3-D, dark](../docs/screenshots/bio_3d_dark.jpg) |
| ![Overview in Arabic (right-to-left)](../docs/screenshots/overview_ar_light.jpg) | |

## Features

- **Onboarding, Simple vs. Advanced & Spotlight Tour**: 4-step personalised setup wizard tuning
  experience, goal, workspace modules, appearance, language, and starting screen with live preview
  and rollback on Skip; app-wide **Simple** (calm beginner default with plain-English Beginner
  Guides and animated 5-step ML & AI Learning Path + 1-click offline Demo AI) vs. **Advanced**
  (all 92 pro views) switch; 6-step interactive in-app **Spotlight Tour** across macOS, Windows,
  and Linux (Wayland & X11); authentic vector Hugging Face & Kaggle icons and single-line scrollable
  strips.

- **Live Everywhere**: real-time Live LLM galaxy & 6-panel telemetry, **Live CellGemma** single-cell
  perturbation mode (`Cell Response − Mean = Residual Response`, live Diff. Expression /
  Perturbation Effects / Obs. vs. Pred. + Stage 2 `ExpressionDecoder`), dedicated live runners for
  diffusion/rectified-flow, VLMs, speech/MusicGen, Mamba/RWKV, CNNs/trees/SVMs, GNNs, RL policies,
  time-series, GANs/flows, and recommenders; live 3-D walk-inside world & WebXR VR/AR; live LaTeX
  Math & AdamW/LoRA lab; live streaming 3-D Datasets, Training loss landscapes, and Agent Lab;
  shared `Workspace::clock`, scrubbing, MP4 & offline HTML recordings.
- **Inspect**: overview, tensors, architecture and byte-level architecture map, 3-D Model MRI,
  live typeset LaTeX **Math** equations verified against the engine, weight health, trust & safety
  scans, model cards, deployment estimator, embeddings, tokenizer.
- **Run**: live generation galaxy with telemetry, chat, perplexity, local OpenAI-compatible server,
  headset (WebXR) mode, hardware estimates, multimodal / speech / vision / diffusion / RL / GNN /
  time-series / recommender runners.
- **Understand**: 3-D walk-inside world, thought timeline, token inspection, logit lens, attention,
  attribution, activation patching, steering, circuits, sparse features, experts, probes, neuron
  biographies, concept search.
- **Evaluate**: benchmarks for every model kind, calibration, failure clustering, Arena Elo
  battles, profiler, red-team bench, memorisation & privacy, agent / trace lab, comparisons.
- **Learn & Science**: 1,041+ interactive algorithms with live traces, races, complexity curve
  fitting, and indexed `.algocat` custom catalogues; full **Bioinformatics & DeepMind AlphaFold DB**
  suite (native AlphaFold DB predicted structures + Leiden PAE domain segmentation + pLDDT
  confidence & IDR profiling, UniProtKB search, experimental RCSB PDB fetch & TM-score/GDT-TS/lDDT
  comparison, InterPro domain annotations, FASTA/FASTQ, SAM/BAM/CRAM v3.0 & v3.1 + `.crai`,
  VCF/BCF, GFF/GTF, BED, `.csi` >512 Mb indexing, PDB/mmCIF 3-D structures & contact maps, Newick,
  AnnData `.h5ad`, mzML, DSSP/Ramachandran, 3Di-inspired local-frame structural alphabet, compact
  Turner 2004 RNA folding, genome browser).
- **Data**: datasets (JSONL / CSV / Parquet / Arrow / Hub / Kaggle), data-prep toolkit, interactive
  3-D datasets.
- **Build & Train**: design a model from scratch, pipeline canvas, training, fine-tuning
  (LoRA / QLoRA / DPO / SimPO / ORPO), model surgery, franken-models.
- **Convert**: GGUF quantisation (K- and I-quants, imatrix), GPTQ / AWQ / HQQ / EXL2 / clean-room
  QuIP# E8P / QuaRot Hadamard rotation, MLX export, Linear / SLERP / Task Arithmetic / TIES / DARE
  merges, dtype casts.
- **Everywhere**: built-in assistant (local or hosted) powered by the same capability catalog;
  NVIDIA (`NVML` / `nvidia-smi` / CUDA) and cross-platform GPU hardware detection with VRAM
  telemetry; quiet once-a-day GitHub Releases monitor with a signature- and SHA-256-verified 1-click updater
  modal;
  25 interface languages including native right-to-left (Arabic, Hebrew, Persian, Urdu); light and
  dark themes.
- **Automation**: one unified capability catalog (550+ capabilities) exposed as a local HTTP API
  (`/v1`, OpenAPI 3.1), an MCP server (stdio and HTTP), and the CLI (`modeldive call …`). See
  [`docs/api_guide.md`](docs/api_guide.md) and [`docs/api.md`](docs/api.md).

## Supported formats

Generated from `FORMATS` in `crates/core/src/readers/mod.rs` by `scripts/gen_readme_tables.py`.

<!-- formats:start -->
| Format | Id | Extensions |
| --- | --- | --- |
| Safetensors | `safetensors` | `.safetensors` |
| GGUF (llama.cpp) | `gguf` | `.gguf` |
| ONNX | `onnx` | `.onnx`, `.onnxtxt`, `.textproto` |
| PyTorch checkpoint | `pytorch` | `.pt`, `.pth`, `.ckpt`, `.bin` |
| NumPy archive | `npz` | `.npz` |
| CTranslate2 model (faster-whisper, OPUS-MT) | `ctranslate2` | `.bin` |
| TensorFlow Lite | `tflite` | `.tflite` |
| NumPy array | `npy` | `.npy` |
| HDF5 weights (Keras .h5, generic) | `hdf5` | `.h5`, `.hdf5` |
| Keras 3 model | `keras` | `.keras` |
| XGBoost model | `xgboost` | `.json`, `.ubj` |
| LightGBM text model | `lightgbm` | `.txt` |
| TensorFlow SavedModel | `tf_savedmodel` | `.pb` |
| TensorFlow frozen graph | `tf_graphdef` | `.pb` |
| TensorFlow checkpoint | `tf_checkpoint` | `.index` |
| Core ML model | `coreml` | `.mlmodel` |
| Core ML package (ML Program) | `coreml_package` | `.mlpackage` |
| OpenVINO IR | `openvino` | `.xml` |
| Caffe model | `caffe` | `.caffemodel`, `.prototxt` |
| Darknet (YOLO) cfg + weights | `darknet` | `.cfg`, `.weights` |
| NCNN param + bin | `ncnn` | `.param`, `.bin` |
| MXNet symbol + params | `mxnet` | `.json`, `.params` |
| PaddlePaddle model (.pdmodel or 3.x PIR .json, + .pdiparams; .pdparams) | `paddle` | `.pdmodel`, `.pdiparams`, `.pdparams` |
| MNN model | `mnn` | `.mnn` |
| Legacy GGML (ggml/ggmf/ggjt/ggla, pre-GGUF llama.cpp and whisper.cpp) | `ggml` | `.bin`, `.ggml` |
| Flax / JAX checkpoint (flax_model.msgpack) | `flax` | `.msgpack` |
| llama2.c checkpoint (stories*.bin) | `llama2c` | `.bin` |
| ONNX Runtime .ort model | `ort` | `.ort` |
| ExecuTorch program (.pte) | `executorch` | `.pte` |
| MATLAB .mat (v5/v7; v7.3 opens as HDF5) | `matlab` | `.mat` |
| Equinox serialised leaves (.eqx) | `equinox` | `.eqx` |
| Orbax checkpoint folder (OCDBT / TensorStore) | `orbax` | (folder) |
| Model inside a zip archive | `archive_zip` | `.zip` |
| Model inside a tar archive (.tar, .tar.gz, .tar.bz2, .tar.xz) | `archive_tar` | `.tar`, `.tgz`, `.gz`, `.bz2`, `.xz` |
| TorchServe model archive | `archive_mar` | `.mar` |
| Model folder (transformers / diffusers / MLX layout) | `directory` | (folder) |
<!-- formats:end -->

## Model kinds that run

Generated from `ModelKind` in `crates/engine/src/kind.rs`. Anything else still opens and can be
inspected. The next table counts the upstream entries we follow: *recognised* means the type is
known and can be opened and inspected; run / partly / inspect only is what `engine::family` says
about its family (`modeldive upstream status` lists the same registries).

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

<!-- kinds:start -->
| Kind | What runs it |
| --- | --- |
| Text Generation | A decoder-only language model, run by `model::Model`. |
| Translation | An encoder-decoder translation model, run by `seq2seq::Seq2Seq`. |
| Speech To Text | Speech to text, run by `whisper::Whisper`. |
| Encoder | An encoder-only text model (BERT family, embedders, rerankers), run by `encoder::Encoder`. |
| Vision Encoder | A picture encoder, run by `vision::Vision`. |
| Network | A general network (CNN, LSTM, MLP, autoencoder…), run by `graph::Network`. |
| Text To Speech | Text to speech (VITS / MMS-TTS), run by `vits::Vits`. |
| Image Generation | A latent diffusion pipeline (Stable Diffusion 1.x / 2.x / XL), run by `sd_pipe::Pipeline`. |
| Policy | A reinforcement-learning policy (SB3 zip, CleanRL state dict), run by `rl_policy::Policy` in the built-in environments of `rl_env`. |
| Forecaster | A time-series forecaster (PatchTST, TimeSeriesTransformer, Informer, Autoformer, Chronos, Chronos-Bolt), run by `ts::Forecaster`. |
| Gnn | A graph neural network (PyTorch Geometric GCN / GraphSAGE / GAT / GIN), run by `gnn::Gnn`. |
| Generative | A GAN generator / discriminator (DCGAN, StyleGAN2) or a normalising flow (Glow, RealNVP), run by `gen::Gen`. |
| Recommender | A recommender (matrix factorisation, two-tower, NeuMF, Wide & Deep, DeepFM, DCN-v2, SASRec, BERT4Rec), run by `rec::Rec`. |
<!-- kinds:end -->

## Build and run

You need a stable Rust toolchain (<https://rustup.rs>). Nothing else.

```sh
cd native
cargo build --release
./target/release/modeldive                         # the app window
./target/release/modeldive path/to/model           # open a model (file, folder or hf://org/name)
./target/release/modeldive summary path/to/model   # JSON summary in the terminal
./target/release/modeldive serve path/to/model     # OpenAI routes + /v1 API + /mcp on 127.0.0.1
./target/release/modeldive mcp                     # MCP over stdio
```

Per platform:

- **macOS** (Apple silicon or Intel): no extra packages. Uses AppKit, Metal, CoreText, Accelerate,
  AVFoundation, and Keychain for secrets.
- **Windows** (x86_64, MSVC toolchain): no extra packages. Uses Win32 (`MapViewOfFile` mmap,
  `DwmFlush` vsync), DirectWrite, WIC, Media Foundation, COM file dialogs, Win32 Credential Manager,
  and UI Automation.
- **Linux** (x86_64): needs X11 & XKB development headers at compile time (`libx11-dev libxkbcommon-dev`
  on Debian/Ubuntu, `libX11-devel libxkbcommon-devel` on Fedora). Wayland, FreeType, HarfBuzz,
  fontconfig, XDG Desktop Portal, Secret Service D-Bus, OpenSSL, and PulseAudio/ALSA are loaded
  dynamically at runtime.

Settings live in `~/Library/Application Support/ModelDive` (macOS) or `~/.modeldive` (elsewhere);
set `MODELDIVE_SETTINGS_DIR` to use another folder. Crash reports and logs are written to its
`logs/` folder (`MODELDIVE_LOG=error|warn|info|debug|off`, default `warn`).

## Checks

```sh
scripts/check_all.sh            # README table check, release build (no warnings), tests, clippy, cross-checks
```

## Documentation

- [`docs/README.md`](../docs/README.md) — index of all documentation
- [`native/ARCHITECTURE.md`](ARCHITECTURE.md) — crate map and how to add views, readers, runners, languages
- [`native/docs/api_guide.md`](docs/api_guide.md) & [`native/docs/api.md`](docs/api.md) — HTTP API, MCP, and CLI
- [`CONTRIBUTING.md`](../CONTRIBUTING.md), [`SPONSORS.md`](../SPONSORS.md), [`SECURITY.md`](../SECURITY.md), [`CHANGELOG.md`](../CHANGELOG.md)

## Licence

MIT. See [`LICENSE`](../LICENSE).
