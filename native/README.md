<div align="center">
  <img src="../assets/logo.png" alt="ModelDive logo" width="96" />
</div>

# The ModelDive app

This folder is the whole app: one native program in Rust with **no external crates**. The model readers, the numerical kernels, the windows and widgets, the 3-D drawing, the equations, the headset page, the HTTP and MCP servers are all here. It runs on macOS, Windows and Linux, works offline, and has no telemetry.

What it does, with pictures and installers: [the main README](../README.md) and [afify.co/modeldive](https://afify.co/modeldive).

![Mindbreaker](../docs/screenshots/mindbreaker_dark.jpg)

| Page group | Pages |
| :--- | :--- |
| **Run** | Live, Chat, the local server, Headset, Hardware, and a page for each other kind of model: Listen, Speak, See, Generate, Forecast, Graph, Recommend, Encode |
| **Understand** | 3-D world, Logit lens, Attention, Attribution, What it relies on, Patching, Steering, Circuits, Features, Experts, Probes, Thought timeline |
| **Inspect** | Overview, Tensors, Architecture, Math, Health, Trust, Embeddings, Tokenizer, Model MRI |
| **Change** | Mindbreaker, Edit, Franken-model, Convert, Design, Canvas |
| **Train** | Train, Loss landscape, Time machine, Training runs |
| **Evaluate** | Benchmark, Eval, Arena, Calibration, Perplexity, Red-team, Memorisation and privacy, Agent lab |
| **Data and science** | Datasets, Datasets 3-D, Data prep, Bioinformatics, Algorithms |
| **Learn** | Start here, Code lab, Tutorial |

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
- **Linux** (x86_64 and ARM64): needs X11 & XKB development headers at compile time (`libx11-dev libxkbcommon-dev`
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
