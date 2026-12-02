# The engine beyond decoder-only LLMs: verification record

What was added to `native/crates/engine` and `native/crates/core` so ModelDive can run a translation
model (Marian), speech recognition (Whisper) and a vision encoder (Qwen2.5-VL ViT), and how each was
checked against its reference implementation.

- Hardware: Apple M4 Pro, 14 cores, 51.5 GB. Rust 1.99 (stable), release build.
- Reference: the repo's `.venv` (PyTorch 2.14.1, transformers 5.19.0, sentencepiece), plus the
  system `python3` (sentencepiece) for tokenizer checks. All models were already on disk; nothing
  was downloaded.
- Test driver: `crates/engine/examples/nonllm.rs`
  (`cargo run --release -p modeldive-engine --example nonllm -- <command> ...`).
- Unit tests: `cargo test --release -p modeldive-engine -p modeldive-core` (attention against its
  plain definition for full / causal / windowed masks and mean weights, the strided matrix product,
  WAV parsing, resampling, Qwen's `smart_resize`).

Shared pieces: `nn.rs` (one attention routine for every mask, working on the projections' natural
`tokens × heads·head_dim` layout through strided Accelerate `sgemm` calls spread over the pool;
`matmul_nt`; sinusoid tables), `spm.rs` (SentencePiece), `audio.rs`, `image.rs`, `kind.rs`.
Weights go through the existing `Linear` (mapped bf16/f16 where the file allows it, parallel
products); nothing is widened to f32 whole except Marian's own f32 checkpoint.

---

## 1. Marian translation (opus-mt-en-ar)

Model: `/Volumes/MAC/Development/Personal/Elgeyzawy translation taste/4. System & deployment/model`
(MarianMTModel, 6 + 6 layers, d_model 512, f32 safetensors, 62,802-token shared vocabulary).

### SentencePiece

`spm.rs` reads the `.spm` protobuf (pieces, scores, types, trainer type, normaliser spec), runs
SentencePiece's normaliser exactly (the compiled `nmt_nfkc` map is a darts-clone double-array trie,
looked up directly; extra-space removal, `▁` escaping, dummy prefix), and the unigram Viterbi cut
(unknown penalty min_score − 10; runs of unknown characters merged into one piece, as SentencePiece
does — found by the check below, then fixed).

Check: our `encode_pieces` against `sentencepiece.SentencePieceProcessor.encode(out_type=str)`.

| Text set | source.spm | target.spm |
|---|---|---|
| 10 hard lines (NFKC ligatures `ﬁ`, full-width `ＡＢＣ`, `①②`, emoji, extra spaces, tabs, Cyrillic, CJK, Arabic, curly quotes) | 10 / 10 identical | 10 / 10 identical |
| 858 lines of the repo's README + docs | 858 / 858 identical | – |

(Before merging unknown runs, the CJK line differed: `你 好 世 界` vs SentencePiece's `你好世界`.)

### Greedy translation against transformers

```
.venv/bin/python marian_ref.py marian_ref.json      # MarianMTModel.generate(num_beams=1, do_sample=False)
nonllm marian MODEL "Hello, how are you today?" ...
```

| Source | Source ids | Target ids | Text |
|---|---|---|---|
| Hello, how are you today? | identical (8) | identical (25) | مرحبًا، كيف حالك اليوم؟ |
| The weather is beautiful and the children are playing in the park. | identical (14) | identical (39) | الطقس جميل والأطفال يلعبون في المتنزه |
| Machine translation has improved dramatically over the last decade. | identical (11) | identical (61) | تحسنت ترجمة الترجم الآلي تحسنًا كبيرًا على مدى العقد الأخير |
| I love reading books about history. | identical (8) | identical (28) | أحب قراءة الكتب عن التاريخ |
| Please send me the report by Friday morning. | identical (10) | identical (40) | أرجوك أرسل إليّ التقرير في صباح الجمعة |

5 / 5 sentences: token-for-token identical output and identical decoded text. First-step logits
(after `decoder_start_token_id`) agree to about 2e-6 – 1e-5, e.g. sentence 1: ours
`[-1.3228121, -6.304997, -4.2352676, -5.176505]`, transformers
`[-1.3228102, -6.3049960, -4.2352695, -5.1765060]`.

Speed: encoder ≈ 0.02–0.03 s; ≈ 23 ms per decoded token with the full live record (self- and
cross-attention per layer, norms, logit lens for every layer through one batched pass of the output
head). Most of that is per-call overhead of the many small (512-wide) matrix products, not arithmetic.

---

## 2. Whisper speech to text (faster-whisper-medium, CTranslate2)

Model: `~/.cache/huggingface/hub/models--Systran--faster-whisper-medium/snapshots/*/`
(`model.bin` WhisperSpec revision 3, format version 6, float16; 24 + 24 layers, d 1024, 16 heads).

### CTranslate2 reader (`core/src/readers/ctranslate2.rs`)

Parses version, spec name/revision, every variable (name, rank, dims, type id, byte count, raw
bytes; float16 / int8 / ... kept as stored, memory-mapped on request), and aliases (here
`decoder/projection/weight` → `decoder/embeddings/weight`). Rank-0 variables (activation, head counts,
`pre_norm`...) are also shown as metadata. Registered for `.bin` files (after the PyTorch check) and for
extension-less files (Hugging Face cache blobs). The Whisper runner opens the folder, so the
`config.json` beside the cache symlink is found. int8 weights (with `weight_scale`) are supported in
the loader (dequantised to f32) but no int8 model was on disk to test it.

### Audio and spectrogram

- `audio::load`: own WAV parser (8/16/24/32-bit PCM, 32/64-bit float, extensible; mixed to mono;
  windowed-sinc resampler) and, for every other format, AudioToolbox `ExtAudioFile` via FFI
  (16 kHz float, file's channels kept and averaged). AIFF from `say` and a 22.05 kHz WAV decoded
  to near-identical samples.
- `whisper::log_mel`: periodic Hann 400 / hop 160, reflect padding, DFT as one matrix product,
  Slaney mel filters, log10 floor 1e-10, max − 8, (x + 4) / 4.

Check against `transformers.WhisperFeatureExtractor(feature_size=80)` on the same 16 kHz samples
(`s2.wav`, 4.18 s): shape (80, 3000); **max abs diff 2.05e-5, mean 1.4e-7** (values range −0.64 … 1.36).

### Numerical parity with transformers

No faster-whisper / ctranslate2 package is installed, so the reference is transformers'
`WhisperForConditionalGeneration` built from the same CTranslate2 weights (the script parses
`model.bin` itself, splits the fused q/k/v and k/v projections, drops the zero k biases), fed
transformers' own spectrogram, with the same suppression (all ids > `<|endoftext|>`, `suppress_ids`,
and `suppress_ids_begin` on the first step). Prompt `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>`.

| `s1_16k.wav` ("The quick brown fox…") | transformers (f32) | ours |
|---|---|---|
| P(en) at language detection | 0.999267 | 0.999268 |
| step 0 top 4 | 440 .67539, 264 .20415, 1702 .07541, 316 .00880 | 440 .67555, 264 .20420, 1702 .07543, 316 .00881 |
| step 1 top 4 | 1702 .95292, 12101 .04225, 2326 .00102, 421 .00049 | 1702 .95317, 12101 .04226, 2326 .00102, 421 .00049 |
| step 2 top 4 | 6292 .93548, 12 .03965, 8030 .01484, 11 .00535 | 6292 .93571, 12 .03966, 8030 .01484, 11 .00535 |
| greedy ids | 440 1702 6292 21026 16704 670 264 14847 3000 13 | identical |

### Transcripts of synthesised speech (`say -o x.aiff "..."`, greedy, language auto-detected)

| Clip | Read through | Detected | Transcript |
|---|---|---|---|
| s1.aiff "The quick brown fox jumps over the lazy dog." | ExtAudioFile | en 0.999 | The quick brown fox jumps over the lazy dog. |
| s1.wav (22.05 kHz, our resampler) | own WAV + resampler | en 0.999 | the quick brown fox jumps over the lazy dog. |
| s2.wav "Machine learning models can now understand human speech remarkably well." | own WAV | en 0.999 | Machine learning models can now understand human speech remarkably well. |
| fr.aiff (voice Amélie) "Bonjour, je voudrais réserver une table pour deux personnes ce soir." | ExtAudioFile | fr 0.990 | Bonjour, je voudrais réserver une table pour deux personnes ce soir. |
| de.aiff (voice Anna) "Heute ist das Wetter in Berlin sehr schön." | ExtAudioFile | de 0.993 | Heute ist das Wetter in Berlin sehr schön. |

Live record per token: cross-attention over 1500 frames per layer (heads averaged), the average of
the six alignment heads from `config.json`, self-attention, norms. The alignment peak moves with the
words: for s1, " The"/" quick" 0.32 s, " brown" 0.62 s, " fox" 1.00 s, " jumps" 1.32 s, " over"
1.60 s, " the" 1.84 s, " lazy" 2.06 s, " dog" 2.42 s.

Speed / memory: open 1.4–1.9 s; encoder 2.6–3 s per 30 s window when warm (24 layers × 1500 frames);
≈ 70 ms per decoded token; peak RSS 2.2 GB (the f16 weights sit at odd offsets in `model.bin`, so
they are copied as 16-bit rather than mapped).

---

## 3. Qwen2.5-VL vision encoder

Model: `/Volumes/SD/video llms/Lance/Qwen2.5-VL-ViT` (`vit.safetensors`, bf16, 32 layers, hidden
1280, 16 heads, window 112 px, full attention at 7/15/23/31, merger to 2048).

- `image::open`: ImageIO + CoreGraphics (sRGB, RGBA drawn over white, as transformers'
  `convert_to_rgb`); binary PPM read by our own code.
- `vision::prepare`: `smart_resize` (factor 28; default `max_pixels` = 1280 × 28 × 28, the limit Qwen
  recommends — transformers' processor default would allow 16,384 tokens), Pillow-style bicubic
  (a = −0.5, antialiased, 8-bit rounding after each pass), CLIP mean/std, patches in the processor's
  2 × 2-block order, the still image repeated as two frames.
- Encoder: patch embedding as one product, window reordering exactly as `get_vision_window_index`,
  2-D axial rotary (theta 10000, rows then columns over half the head, rotate-half), RMSNorm 1e-6,
  SwiGLU, windowed `Mask::Spans` / full layers, merger (RMSNorm, 4 × 1280 → 5120 → GELU → 2048),
  window order undone.

### Forward parity (`vision_ref.py`)

transformers `Qwen2_5_VisionTransformerPretrainedModel` (eager attention, weights upcast to f32, all
keys matched strictly), fed **our** patches with `grid_thw = [1, 24, 46]` (`bg.jpg`, 640 × 337 →
644 × 336):

| | value |
|---|---|
| merged output | 276 × 2048 |
| max abs diff | 1.33e-3 (outputs average 1.50 in magnitude) |
| mean abs diff | 1.40e-5 |
| minimum cosine over the 276 embeddings | 0.9999998 |

### Preprocessing against `Qwen2VLImageProcessor(min_pixels=3136, max_pixels=1003520)`

| Input | grid | pixel_values max diff | mean diff |
|---|---|---|---|
| bg.png (lossless) | [1, 24, 46] identical | 0.029 (≤ 2 of 255 levels, 3e-6 of values > 0.02) | 3.3e-5 |
| bg.jpg | [1, 24, 46] identical | 0.34 | 4.9e-3 |

The resize matches Pillow to rounding; the JPEG difference comes from Apple's JPEG decoder versus
libjpeg (PIL), not from the processing.

Speed: 1.7–1.9 s for 1104 patches warm (≈ 55–75 ms per layer); the first run from the SD card is
I/O bound (15 s) while the mapped weights are read in. Peak RSS 1.6 GB.

Live record per layer: attention of a chosen patch (`Focus::Patch(row, col)`) or attention received
per patch averaged over all queries (`Focus::Average`), heads averaged, in picture order; patch
feature norms; whether the layer was windowed or full.

---

## 4. `kind::detect`

| Path | Result |
|---|---|
| Marian folder | Translation — "Marian translation model (6 encoder + 6 decoder layers, eng → ara)" |
| faster-whisper snapshot folder, and its `model.bin` | SpeechToText — "Whisper speech recognition (CTranslate2), 99 languages" |
| Qwen2.5-VL-ViT folder, and `vit.safetensors` | VisionEncoder — "Qwen2.5-VL vision encoder (32 layers, 14 px patches)" |
| folder with a `LlamaForCausalLM` config | TextGeneration — "Language model (LlamaForCausalLM)" |
| `/tmp`, Lance_3B (no `config.json`) | Unknown |

---

## Reference scripts (kept outside the repo; reproduced here)

`marian_ref.py`: `MarianTokenizer` + `MarianMTModel.generate(**enc, num_beams=1, do_sample=False,
max_new_tokens=128)` per sentence, plus `model(**enc, decoder_input_ids=[[62801]]).logits[0, 0, :8]`.

`mel_ref.py`: read the WAV as int16 / 32768, `WhisperFeatureExtractor(feature_size=80)(a,
sampling_rate=16000).input_features[0]`, compare with the dumped `nonllm mel` output.

`whisper_ref.py`: parse `model.bin` (u32 version, u16-length strings, u32 count, per variable: name,
u8 rank, u32 dims, u8 type, u32 bytes, data), build `WhisperConfig(vocab_size=51865, num_mel_bins=80,
encoder_layers=24, decoder_layers=24, encoder_attention_heads=16, decoder_attention_heads=16,
d_model=1024, encoder_ffn_dim=4096, decoder_ffn_dim=4096)`, map `encoder/layer_i/self_attention/linear_0`
→ q/k/v (k without bias), `linear_1` → out_proj, `ffn/linear_0|1` → fc1/fc2, `*/layer_norm/gamma|beta`,
decoder `attention/linear_0` → encoder_attn.q, `linear_1` → k/v, `linear_2` → out; `proj_out` = embeddings;
`load_state_dict` reported no missing or unexpected keys. Greedy loop with the suppression above.

`vision_ref.py`: `Qwen2_5_VLVisionConfig(**config.json)` with eager attention,
`load_state_dict({k: v.float()}, strict=True)`, forward on the dumped patches, compare `pooler_output`;
also run `Qwen2VLImageProcessor` on the same picture and compare `pixel_values`.
