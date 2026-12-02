# Third-Party Notices & Licence Audit

ModelDive's native application links **no third-party Rust crates or external libraries**
(`native/Cargo.lock` lists only the workspace's own crates). At run time it binds exclusively to
the host operating system's native frameworks (AppKit, CoreText, AVFoundation, Accelerate on
macOS; Win32, DirectWrite, Media Foundation on Windows; X11, FreeType, fontconfig,
PulseAudio/ALSA on Linux), none of which are bundled with ModelDive.

Where ModelDive implements interoperability with external file formats, open specifications, or
permissively licensed reference projects (MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, or public
domain), the relevant attributions are recorded below. Every item has been audited for full
compatibility with ModelDive's MIT licence.

## Interoperability, Specifications, and Permissively Licensed References

| Project / Specification | Licence | Scope in ModelDive | Location |
|---|---|---|---|
| ggml / llama.cpp (ggml-org) | MIT | GGUF container layout; block quant formats and dequantisers; K-quant, IQ, and TQ quantisers; IQ grid tables; tensor type heuristics; split-GGUF layout; imatrix and control-vector formats; Hugging Face → GGUF tensor name maps and Q/K permutation | `core/src/readers/gguf.rs`, `core/src/readers/quant.rs`, `core/src/readers/iq_tables.rs`, `engine/src/weights/*` |
| whisper.cpp / legacy ggml | MIT | Legacy `ggml` / `ggmf` / `ggjt` container and Whisper header layouts | `core/src/readers/ggml_legacy.rs` |
| PEFT (Hugging Face) | Apache-2.0 | LoRA adapter safetensors layout, `merge_and_unload`, rsLoRA scaling, initialisation, `target_modules` rules | `engine/src/weights/lora.rs`, `engine/src/train/` |
| transformers / diffusers / tokenizers (Hugging Face) | Apache-2.0 | Reference model architecture configs, `tokenizer.json` semantics, chat templates, logits processors, diffusion schedulers | `engine/src/*` |
| GPTQ (IST-DASLab) / AutoGPTQ / GPTQModel | Apache-2.0 / MIT | `fasterquant` Hessian quantisation and checkpoint layout (`qweight`, `qzeros`, `g_idx`) | `engine/src/weights/hfquant.rs`, `ops.rs` |
| AWQ (mit-han-lab) / AutoAWQ | MIT | Activation-aware scale search and quantised layout | `engine/src/weights/hfquant.rs` |
| ExLlamaV2 | MIT | EXL2 measurement, bit allocation, and checkpoint layout | `engine/src/weights/exl2.rs` |
| AQLM | Apache-2.0 | Additive quantisation checkpoint reader (`decode_aqlm`) | `core/src/readers/hfquant.rs` |
| HQQ (Mobius Labs) | Apache-2.0 | Half-quadratic quantiser and reader | `engine/src/weights/hfquant.rs`, `core/src/readers/hfquant.rs` |
| QuaRot (Ashkboos et al., NeurIPS 2024) | Apache-2.0 | Offline orthogonal Hadamard rotation ($W_{\text{in}} Q$, $Q^T W_{\text{out}}$) for RMSNorm decoders (no non-commercial code used) | `engine/src/weights/hfquant.rs` |
| mlx-lm (Apple) | MIT | MLX quantised layouts, mixed-precision predicates, conversion config | `core/src/readers/mlx.rs`, `engine/src/weights/mlx_out.rs` |
| bitsandbytes | MIT | NF4 / FP4 / int8 checkpoint layouts | `core/src/readers/hfquant.rs`, `engine/src/weights/hfquant.rs` |
| ONNX / ONNX Runtime (ORT) | Apache-2.0 / MIT | Protobuf schema field numbers, ONNX / ONNX-ML operators, FlatBuffers ORT slots | `core/src/readers/onnx*.rs`, `core/src/readers/ort.rs` |
| ExecuTorch (Meta) | BSD-3-Clause | `program.fbs` FlatBuffers schema layout | `core/src/readers/executorch.rs` |
| TensorFlow / TFLite | Apache-2.0 | SavedModel, GraphDef, checkpoint, and TFLite FlatBuffers layouts | `core/src/readers/tensorflow.rs`, `core/src/readers/tflite.rs` |
| coremltools (Apple) | BSD-3-Clause | Core ML protobuf / MIL layouts | `core/src/readers/coreml.rs` |
| OpenVINO | Apache-2.0 | IR XML / `.bin` layout | `core/src/readers/openvino.rs` |
| scikit-learn / XGBoost / LightGBM / CatBoost / libsvm | BSD-3-Clause / Apache-2.0 / MIT | Model file layouts, tree evaluation rules, and libsvm pairwise multiclass coupling | `core/src/readers/{sklearn,xgboost,lightgbm,catboost}.rs`, `engine/src/graph/ml.rs` |
| PaddlePaddle / MXNet / Caffe / Darknet / ncnn / MNN | Apache-2.0 / BSD-2-Clause / Public Domain / BSD-3-Clause | Model file layouts | `core/src/readers/*` |
| Gymnasium (Farama Foundation) | MIT | CartPole, MountainCar, Pendulum, and Acrobot physics dynamics | `engine/src/rl_env.rs` |
| FreeBSD / Apple libc `qsort` | BSD-3-Clause | Deterministic tie-ordering comparator matching `libggml` IQ1 quantisation | `engine/src/weights/iq.rs` (`bsd_qsort`) |
| Snappy, LZ4, bzip2, xz/LZMA, DEFLATE, Zstandard | Public specifications (BSD / Public Domain / RFC) | Clean-room decoders written from published specifications | `core/src/codec/*`, `core/src/datasets/compress.rs` |
| Apache Parquet / Thrift / Arrow | Apache-2.0 (specifications) | Columnar file format readers | `core/src/datasets/*` |
| SAM / BAM / CRAM / VCF / BCF / PDB / mmCIF / FASTA / FASTQ / GFF3 / BED | Open bioinformatics specifications (GA4GH / wwPDB / HTS-specs) | Clean-room readers and algorithms written from published specifications | `core/src/bio*.rs` |

## Clean-Room Implementations from Published Academic Literature (Own Work, MIT)

| Area | Mathematical / Paper Basis | Status | Location |
|---|---|---|---|
| Hadamard matrices (orders 12–172 & $K \cdot 2^k$) | Sylvester (1867), Paley Type I & II (1933), Williamson (1944), Baumert–Hall (1965), Goethals–Seidel (1967), Cooper–Wallis (1972) — generated purely algebraically in Rust with zero external tables | Own work (MIT) | `core/src/hadamard_tables.rs`, `core/src/quip.rs` |
| QuIP# 2-bit E8P lattice quantiser | Tseng et al., *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* (ICML 2024, arXiv:2402.04396); Conway & Sloane (IEEE Trans. Inf. Theory, 1982) exact parity-flip $E_8$ nearest-neighbour search | Own work (MIT) | `core/src/quip.rs`, `engine/src/weights/quip.rs` |
| Model merging | Linear interpolation; Shoemake (SIGGRAPH 1985) SLERP; Ilharco et al. (ICLR 2023) Task Arithmetic; Yadav et al. (NeurIPS 2023) TIES-Merging; Yu et al. (ICML 2024) DARE | Own work (MIT) | `engine/src/weights/merge.rs` |
| RNA secondary-structure folding | Turner (2004) nearest-neighbour thermodynamic parameters and Zuker–Stiegler dynamic programming | Own work (MIT) | `core/src/bio*.rs` |

## Data Assets Embedded in the Binary

| Asset | Origin | Status |
|---|---|---|
| `studio/assets/lang/*.tsv` | Written specifically for ModelDive (25 interface languages) | Own work (MIT) |
| `studio/assets/afify_company.svg` | Author's original brand mark | Own work (MIT) |
| `studio/assets/sample_speech.wav` | Clean-room 16 kHz mono 16-bit PCM speech clip generated mathematically via a pure-Python Klatt cascade formant resonator synthesizer (Peterson & Barney 1952; Klatt 1980); zero third-party voice recordings | Own work (MIT, generated 2026-11-27) |
| `studio/assets/design/blocks.json`, `studio/assets/design/templates.json` | Synthetic architecture block definitions and model templates authored for ModelDive | Own work (MIT, audited 2026-11-27) |
| `studio/assets/agentlab/*.json`, `studio/assets/agentlab/*.jsonl` | Synthetic OpenTelemetry / trace test fixtures authored for ModelDive | Own work (MIT, audited 2026-11-27) |
| Application icon | Procedurally drawn in Rust (`studio/src/icon.rs`) | Own work (MIT) |

System fonts are resolved at run time through the operating system (CoreText, DirectWrite,
fontconfig); no font files are bundled.

## ModelDive's Licence

ModelDive is distributed exclusively under the **MIT License** — see [`LICENSE`](../LICENSE) at the
repository root.
