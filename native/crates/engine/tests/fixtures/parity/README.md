# Parity fixtures

Tiny files written by the reference tools from random or made-up weights, with the answers those
tools gave. No third-party model weights. `tests/formats_closing*.rs`, `tests/bio_encoders.rs` and
`src/bio_esm.rs` compare our readers and runners with them.

- `closing/`: zstd, safetensors, gguf-py, scikit-learn 1.9, CatBoost 1.2, coremltools 9 and Apple Core ML, h5py 3.16, TensorFlow 2.21, ONNX Runtime 1.31, PyTorch 2.15, MNN, NCNN, Caffe's equations.
- `final/`: Orbax 0.12 with TensorStore 0.1, PyTables 3.10 (Blosc), libaec (SZIP), h5py 3.11 (`easb.h5`), CatBoost, ONNX Runtime, PyTorch, coremltools.
- `bio_encoders/`, `esm_tiny/`: transformers 5.19 configurations with random weights and torch's outputs.

Where the comparison is exact, the JSON holds the length and SHA-256 of the little-endian `f32`
values instead of the values.
