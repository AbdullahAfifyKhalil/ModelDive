# Live network: a general network runner and a view per family (2026-11-10)

## What was built

- `native/crates/engine/src/graph.rs` (+ `graph/{ops,rnn,torch,input,tests}.rs`): a pure-Rust ONNX
  interpreter on f32 NCHW tensors. Nodes run in order, and a callback sees every node's output
  (index, node, borrowed tensor, seconds, and for LSTM/GRU/RNN a per-step trace) and can stop the run.
  Values are freed after their last use. Conv is im2col + Accelerate `cblas_sgemm`, with a 1×1 fast
  path and im2col rows filled across the thread pool.
- Graph-less loaders (`graph/torch.rs`): PyTorch state dicts / safetensors recognised from tensor
  names and shapes: `nn.LSTM`/`nn.GRU`/`nn.RNN` stacks (with optional embedding and linear head, torch
  gate order converted to ONNX's), MLPs (chain of linears, ReLU assumed), simple sequential CNNs
  (convs + optional batch norm + linears; padding, pooling and input size inferred so the flattened
  size meets the first linear, or global average pooling when it equals the channel count).
- `Family { Convolutional, Recurrent, Mlp, Transformer, Autoencoder, Other }` from the op census and
  input/output shapes; `ModelKind::Network(Family)` in `engine/src/kind.rs` (ONNX files, and weight
  files without a config.json whose layers are recognisable).
- Input preparation (`graph/input.rs`): pictures (resized, grey for one channel, ImageNet
  normalisation for 3-channel ≥128 px inputs), text via `vocab.txt`/`vocab.json` (characters or words,
  else typed integers, else character codes), CSV sequences, flat vectors (or a small picture for
  64/784-wide inputs), and a built-in sine/square/saw/noise generator. Labels from
  `<stem>.labels.txt`, `labels.txt`, `labels.json`, `classes.txt`, `synset.txt` when they match the
  output width.
- `modeldive net MODEL INPUT [RUNS]`: runs a network and prints its outputs and best time (used by
  the parity script).
- `native/crates/studio/src/views/live_net.rs`: the "Live network" view (group Run; only for
  `ModelKind::Network`). 87 new strings, translated into all 24 languages.

### Operators

Conv (groups, dilations, strides, pads, auto_pad; 1-D and 2-D), ConvTranspose (groups, output_padding,
output_shape, auto_pad), MaxPool, AveragePool (ceil_mode, count_include_pad), GlobalAveragePool,
GlobalMaxPool, BatchNormalization, InstanceNormalization, LayerNormalization, Relu, LeakyRelu, PRelu,
Sigmoid, Tanh, Elu, Celu, Selu, Gelu (exact and tanh), HardSigmoid, HardSwish, Mish, Softplus,
Softsign, ThresholdedRelu, Clip (attribute and input forms), Softmax, LogSoftmax (opset <13 flattening
too), Gemm, MatMul (batched, broadcast, 1-D promotion), Add, Sub, Mul, Div, Pow, Mod, Min, Max, Sum,
Mean, Sqrt, Exp, Log, Neg, Abs, Erf, Reciprocal, Floor, Ceil, Round, Sin, Cos, Sign, Not, IsNaN, Equal,
Less(OrEqual), Greater(OrEqual), And, Or, Xor (all with numpy broadcasting), Concat, Flatten, Reshape
(0 and -1, allowzero), Transpose, Squeeze, Unsqueeze (input and attribute forms), Slice (negative
steps, clamping), Gather, Shape (start/end), Size, Constant (value/value_float(s)/value_int(s)),
ConstantOfShape, Cast, CastLike, Identity, Dropout, Pad (constant/reflect/edge, negative pads, axes),
Resize/Upsample (nearest with every nearest_mode, linear; half_pixel, asymmetric, align_corners,
pytorch_half_pixel, tf_half_pixel_for_nn), ReduceMean/Sum/Max/Min/Prod/SumSquare/L2 (axes as
attribute or input, keepdims, noop_with_empty_axes), ArgMax/ArgMin, Where, Expand, Tile, Range, Split
(sizes input/attribute/num_outputs), DepthToSpace (DCR/CRD), SpaceToDepth, LSTM (peepholes, clip,
custom activations, layout), GRU (linear_before_reset 0 and 1), RNN — each forward, reverse or
bidirectional. Anything else fails with "The operator X (node N) is not supported yet".

The ONNX reader (`core/src/readers/onnx.rs`) now keeps the values of tensor-valued attributes (up to
1M elements) so Constant nodes can run.

## Parity (`research/test-models/parity.py`)

Each model is run by `modeldive net` and by onnxruntime 1.30 (ONNX graphs) or PyTorch 2.14 (the
graph-less CNN state dict; the other state dicts are compared to their ONNX twins, which hold the same
weights) on the exact input tensor ModelDive built. "relative" is max|Δ| / max|reference|.

| model | family | parameters | max abs diff | relative | best of 5 |
|---|---|---:|---:|---:|---:|
| cnn_digits.onnx (3 conv, BN folded, GAP + linear) | Convolutional | 23,946 | 1.9e-6 | 1.3e-7 | 0.37 ms |
| resnet18.onnx (torchvision, random init, 224²) | Convolutional | 11,680,872 | 3.8e-6 | 1.2e-6 | 24–38 ms |
| bilstm_text.onnx (embedding + 2-layer bidirectional LSTM) | Recurrent | 22,900 | 7.2e-7 | 4.8e-7 | 0.31 ms |
| gru_wave.onnx | Recurrent | 3,492 | 9.5e-7 | 1.7e-7 | 0.15 ms |
| mlp_digits.onnx | MLP | 4,546 | 1.9e-6 | 1.3e-7 | <0.01 ms |
| conv_autoencoder.onnx (conv ↓, 12-d code, conv-transpose ↑) | Autoencoder | 52,476 | 6.3e-7 | 6.5e-7 | 0.20 ms |
| tiny_transformer.onnx (1 encoder block, 178 nodes) | Transformer | 11,588 | 1.5e-7 | 2.8e-7 | 0.19 ms |
| conv1d_wave.onnx (1-D convs, pools, LogSoftmax) | Convolutional | 772 | 9.5e-7 | 1.1e-7 | 0.14 ms |
| bilstm_text_state.pt (graph built from the state dict) | Recurrent | 22,900 | 7.2e-7 | 4.8e-7 | 0.16 ms |
| gru_wave_state.safetensors | Recurrent | 3,492 | 9.5e-7 | 1.7e-7 | 0.06 ms |
| mlp_digits_state.pt | MLP | 4,546 | 1.9e-6 | 1.3e-7 | 0.01 ms |
| seq_cnn_state.pt (vs PyTorch) | Convolutional | 9,098 | 1.9e-6 | 7.7e-8 | 0.17 ms |

All within 1e-4 relative. ResNet-18 times varied with machine load (an ffmpeg encode and Xcode builds
were running); unloaded it was 24 ms. Unit tests (`cargo test -p modeldive-engine graph`) check conv
(padding, stride, bias, groups, dilation), conv-transpose, max/avg/global pools incl. ceil mode,
LSTM and GRU (incl. reverse) step by step against hand-computed values, broadcasting, slice, gather,
matmul and bilinear resize.

Note: the legacy exporter froze the attention reshapes of `tiny_transformer.onnx` at the traced
length, so it only takes 25 tokens (onnxruntime fails the same way on other lengths).

## Frame times

`MODELDIVE_BENCH=100 target/release/modeldive snapshot MODEL "Live network" out.png dark`
(2880×1800, after the run; machine load average ≈ 8–12 at the time):

| style | model | frame_ms |
|---|---|---:|
| (baseline: Overview page) | — | 2.9 |
| eye | cnn_digits.onnx | 5.0 |
| eye | resnet18.onnx | 5.8 |
| eye | seq_cnn_state.pt | 4.7 |
| tape | bilstm_text.onnx (end / mid-play) | 7.6 / 4.3 |
| tape | bilstm_text_state.pt | 5.6 |
| tape | gru_wave.onnx / gru_wave_state.safetensors | 5.6 / 5.8 |
| lattice | mlp_digits.onnx / mlp_digits_state.pt | 7.0 / 7.3 |
| hourglass | conv_autoencoder.onnx | 4.1 |
| flow | tiny_transformer.onnx | 3.2 |
| flow | conv1d_wave.onnx | 2.4 |

What made the difference: heat images are built once per node when it arrives; small pictures and
the CAM composite are upscaled once into cached bitmaps and drawn unsmoothed (bilinear drawing of a
28 px picture into 400 device px cost ~4 ms per picture); the tiles behind the front of each stack
are drawn only through clip strips of their visible edges; the MLP draws only its 70 strongest
weight × activation edges per layer pair.

## The styles

- **Convolutional — the eye** (`cnn_s.png`, `resnet_s.png`, `seqcnn_state_s.png`): the input on
  the left with the receptive field of the hovered feature-map cell (or of the strongest cell of the
  chosen layer); a flow of tile stacks (strongest 8 channels per layer, tile size ∝ log spatial size,
  stack depth ∝ log channels, fading in as the replay reaches them), wrapping into rows past 14
  layers; vector layers as bar columns; a per-layer strip (zeros after ReLU, mean/max activation,
  ms); "where it looked": a true CAM when the head is GAP → linear, else the mean of the last feature
  map; top-5 bars; first-layer kernels as RGB (or diverging) tiles; the chosen layer's 8 strongest
  channels up close. Click a column to choose it.
- **Recurrent — the tape** (`lstm_s.png`, `lstm_mid_s.png`, `gru_s.png`, `gru_state_signal_s.png`):
  tokens (or the signal) along a tape; the hidden state as a heat column per step drawing in behind
  a playhead; a second tape running right-to-left for the backward direction; gate lanes
  (input/forget/cell/output for LSTM, update/reset/candidate for GRU) with their mean as a line;
  cell-state traces of the 5 busiest units; the output after the last step; hovering a step lists
  the units that changed most and the mean forget/input gate. Layer chooser for stacked RNNs.
  Signal buttons (sine/square/saw/noise) for numeric inputs.
- **MLP — the lattice** (`mlp_s.png`, `mlp_state_s.png`): layers of nodes (subsampled to 22), lit
  by activation; the strongest weight × activation edges bright (orange positive, blue negative);
  pulses travel the strongest edges while a layer fires; the last layer as probabilities with
  labels; for 64- or 784-wide inputs an 8×8 / 28×28 drawing pad that runs the network on release.
- **Autoencoder — the hourglass** (`ae_s.png`): input → shrinking stacks (orange) → the code as a
  bar strip (gold) → growing stacks (teal) → reconstruction, with an error map and MSE/PSNR.
- **Other graphs — the flow** (`transformer_s.png`, `conv1d_s.png`): nodes in dependency columns
  (wrapping into rows), coloured by op family, pulsing as they run, with shapes on the edges and a
  heat thumbnail of each output; constants and the small integer shape computations exporters add
  are hidden.

All share the top strip (family, layers, parameters, input shape, time), the pace bar
(play/pause, one step, speed 0.5–60 per second, scrubber over layers or time steps), tooltips with
exact numbers, `context()` for the assistant (origin, input, top predictions, slowest nodes, sparse
layers, largest activation, recurrent layers with mean forget gate), and `act("run", {input})`.
`MODELDIVE_NET_AT=0.55` with `MODELDIVE_AUTOSTART` renders a snapshot part-way through the replay.

Snapshots: `native/.work/net/*.png` (full size) and `*_s.png` (1300 px).

## Test models

`research/test-models/make_models.py` regenerates everything (≈2 minutes on CPU; 0.8 MB kept here):
a CNN, MLP and conv autoencoder trained briefly on sklearn digits (upscaled to 28×28), a
bidirectional LSTM and a tiny transformer trained on four synthetic "languages" of characters, a GRU
and a 1-D CNN trained on sine/square/saw/noise waves, and a plain sequential CNN saved only as a state
dict. `--resnet DIR` also writes a random-init ResNet-18 (45 MB, kept in `native/.work/net/`, not
here) and a test pattern.

## Not done / limits

- Recurrent outputs are shown after the last step only (the head runs on the final state); no
  per-step output distribution.
- The flow style has no zoom/pan; very large graphs (thousands of nodes) get tiny boxes.
- Graph-less loaders assume ReLU and (for CNNs) 2×2 max pooling or none; a state dict with other
  activations or strides will run with the wrong architecture. The origin line says what was assumed.
- ConvTranspose/Resize receptive fields are approximated (only the eye uses them, on encoders).
- Not supported: 3-D convolution, Einsum, Trilu, Attention-domain contrib ops, quantised ONNX ops
  (QLinear*), If/Loop/Scan subgraphs, string tensors.
- The drawing pad and hover interactions were checked by code path, not by driving a live window.

# Live network, round 2: the five limits (2026-11-11)

## 1. Interaction, tested headlessly

- `snapshot` takes `MODELDIVE_INPUT`, a script of pointer events played after the view settles
  (`move X,Y · down · up · click X,Y · dblclick X,Y · drag X0,Y0 X1,Y1 [N] · scroll X,Y,DY · wait N`,
  points, `;`-separated); the view then settles again and is drawn with the pointer where the script
  left it, so hover states and tooltips show. With `MODELDIVE_BENCH` the timed frames keep that
  pointer (a hover frame is benched, not an idle one).
- Bugs found and fixed: the drawing pad stopped a stroke (and never ran) when the pointer left the
  pad while pressed; the first stroke was painted over the grey built-in example instead of a blank
  pad; a rerun asked for while a run was going was dropped; the receptive field used the width for
  both axes (non-square pictures); **every dropdown in the app closed on the click that opened it**
  (`ui.rs` popup: the opening press counted as a press outside) — fixed with a `fresh` flag; a
  finished run computed the replay length before the plan existed (snapped to 0 after a rebuild).
- The flow style zooms (scroll / pinch, about the pointer), pans (drag) and resets (double-click);
  nodes outside the view are skipped.
- Snapshots: `native/.work/netfix/click_hover_s.png` (column clicked → gold, layer panel shows it;
  hover on a map cell → receptive field + tooltip), `drawn_digit_s.png` (a 7 drawn by two drags on
  the 8×8 pad → "seven 100%", hover tooltip on a node), `flow_zoom_s.png`.

## 2. A prediction per time step

`Network::per_step` (`engine/src/graph/steps.rs`, CLI `modeldive steps MODEL INPUT`): if the output
has a step axis (taggers) its rows are used ("the network's own output per step"); otherwise the
nodes after the last recurrent layer are rerun once per step with `Y` cut after step t and `Y_h`
replaced by step t's state ("head applied to each step"). The tape gets a PREDICTION lane (class
where it changes, tint by confidence, confidence trace), the OUTPUT panel follows the scrubber, and
the hover tooltip names the step's prediction. Checked: the last row equals the real output for
gru_wave (onnx and safetensors), seq_classifier (bi-LSTM reading `y[:, -1]`) and seq_tagger; for
bilstm_text (head reads bidirectional `Y_h`) the last row differs, as it must: the backward half at
step t is the backward state *at* t, not after the whole reverse pass.
Snapshots: `lstm_steps_s.png`, `tagger_steps_s.png`.

## 3. Operators

- ONNX reader keeps subgraph attributes (with their initializers) and node domains.
- Runner: subgraphs run with outer-scope capture (`Scope`), captured values kept alive until the
  node runs; **If, Loop, Scan** (`graph/control.rs`).
- **3-D** Conv / ConvTranspose (as sums of 2-D convolutions over depth), MaxPool / AveragePool
  (ceil mode, pads, dilations); BatchNorm / GlobalPool / InstanceNorm already rank-generic.
- **Quantised** (`graph/quant.rs`): QuantizeLinear / DequantizeLinear (per-axis, saturation from the
  zero point's dtype or `output_dtype`), DynamicQuantizeLinear, QLinearConv, QLinearMatMul,
  ConvInteger, MatMulInteger, QGemm, QLinearAdd/Mul, QLinearGlobalAveragePool, QLinearAveragePool,
  QLinearSigmoid/LeakyRelu/Softmax, QLinearConcat. Integer products are summed in f64
  (`ops::precise`, cblas_dgemm) so they are exact; requantisation rounds half to even like ORT.
- **Einsum** (pairs as transposes around MatMul, else direct), TopK, NonMaxSuppression,
  GatherElements, ScatterElements, GatherND, ScatterND, CumSum, Trilu, GroupNormalization (opset 18
  and 21), MeanVarianceNormalization, LpNormalization, LRN, GridSample (linear/nearest; zeros,
  border, reflection), OneHot, NonZero, Hardmax, ReduceL1/LogSum/LogSumExp, Shrink, EyeLike,
  Compress, Swish, IsInf, BitShift, Tan/Asin/Acos/Atan/Sinh/Cosh/Asinh/Acosh/Atanh; Resize gained
  cubic (coeff a, exclude_outside), `axes`, keep_aspect_ratio_policy, half_pixel_symmetric.
- Inputs: 5-D clips (`Wants::Clip`; a picture becomes a sliding clip, Kinetics normalisation) and
  batch-less `[C, H, W]` pictures (detection models, no ImageNet normalisation).
- View: 3-D maps are recorded at every depth (8 strongest channels, ≤56 px) and drawn one slice at
  a time with a depth scrubber; quantised layers count as layers (eye columns, kernels, captions).
  Snapshots: `r3d_s.png`, `r3d_depth_s.png` (slice 95 %), `quant_s.png`, `resnet18_f_qdq_s.png`,
  `ssdlite_s.png`.

## 4. Graph-less PyTorch files

- Pickle reader: objects now remember their class (`__class__`); the torch reader turns a whole
  pickled `nn.Module` (`torch.save(model)`) into state-dict names plus a `modules` list (path,
  class, settings: kernel, stride, padding, dilation, groups, negative_slope, eps…), and keeps
  dicts of settings saved beside the weights (`{"hparams": {...}}`).
- `graph/torch.rs` rebuilds pickled models layer by layer (convs 1-3-D, linear, norms, 20
  activations, pools, adaptive pool to 1, flatten, upsample, embedding, LSTM/GRU/RNN); the input
  size is found by trying sizes until every layer fits. State dicts read `activation` / `pool` /
  `input_size` hints from saved settings and config.json, and list every CNN layout (padding,
  pooling placement 1/2/3/none, flatten vs global vs adaptive k×k) that meets the first linear
  layer's width.
- Each fact is reported as recorded / inferred from shapes / assumed / chosen (`TorchInfo`); the
  view shows them and offers dropdowns (activation, max/average pooling, layout) that rebuild and
  rerun the network; the CLI takes `act=… pool=… layout=N`. Snapshot: `controls_s.png` (GELU and
  average pooling chosen; matches PyTorch).

## 5. Real-world architectures (random weights, nothing downloaded)

No ONNX/PyTorch models were found on the machine outside our own test folders. `test-models/real/
make_real.py` exports them with the local torch 2.14 / torchvision 0.29 / onnxruntime 1.30
(VGG-16, 553 MB, deleted after the run; 552 MB kept). `parity.py --real` compares with onnxruntime
(quantised graphs: graph optimisation off, error also in output LSBs) or PyTorch (.pt files).

| model | nodes | params | max relative error | ModelDive ms |
|---|---:|---:|---:|---:|
| mobilenet_v2 | 170 | 3.5 M | 1.2e-6 | 19 |
| mobilenet_v3_large | 147 | 5.5 M | 1.3e-6 | 19 |
| resnet50 | 122 | 25.5 M | 1.4e-6 | 24 |
| efficientnet_b0 | 257 | 5.3 M | 1.1e-6 | 50 |
| densenet121 | 372 | 8.0 M | 8.1e-7 | 31 |
| squeezenet1_1 | 83 | 1.2 M | 3.3e-7 | 5 |
| shufflenet_v2_x1_0 | 374 | 2.3 M | 7.0e-7 | 8 |
| vgg16 | 48 | 138 M | 4.0e-6 | 41 |
| regnet_y_400mf | 217 | 4.3 M | 7.1e-7 | 28 |
| convnext_tiny | 454 | 28.5 M | 8.3e-7 | 215 |
| resnet18 (float) | 49 | 11.7 M | 1.1e-6 | 10 |
| resnet18 QOperator (QLinearConv…) | 34 | 11.7 M | exact (0 LSB) | 31 |
| resnet18 QDQ | 140 | 11.7 M | 1 LSB (1.4e-2) | 33 |
| mobilenet_v2 QOperator | 137 | 3.5 M | exact | 38 |
| mobilenet_v2 QDQ | 373 | 3.6 M | exact | 26 |
| U-Net (4 levels, bilinear up) | 53 | 3.3 M | 6.9e-7 | 193 |
| r3d_18 (3-D CNN, 16×112²) | 48 | 33.4 M | 5.3e-7 | 186 |
| SSDlite320 MobileNetV3 (NMS, TopK, If, GatherND…) | 1890 | 2.4 M | exact (300 boxes) | 51 |
| bi-LSTM ×2 classifier | 39 | 0.34 M | 3.8e-7 | 0.2 |
| bi-GRU ×3 tagger | 37 | 0.18 M | 5.2e-7 | 0.7 |
| TCN | 99 | 35 K | 9.4e-8 | 0.5 |
| VAE | 7 | 0.64 M | 1.1e-7 | <0.1 |
| scripted Loop + If | 14 | 340 | 1.2e-7 | <0.1 |
| ops zoo (Einsum, GroupNorm, GridSample, cubic Resize, TopK, ScatterND…) | 20 | 198 | 3.8e-7 | 0.2 |
| Scan + 3-D ConvTranspose + ceil 3-D MaxPool | 8 | 168 | 6.2e-8 | 0.2 |
| pickled whole nn.Sequential (vs PyTorch) | — | 12 K | 7.9e-8 | 0.06 |
| state dict + hparams (vs PyTorch) | — | 52 K | 5.8e-8 | 0.2 |
| bare state dict, act=gelu pool=avg (vs PyTorch) | — | 52 K | 5.8e-8 | 0.25 |

The QDQ resnet18 differs by one LSB in places: between its Q/DQ pairs it runs float convolutions,
whose rounding differs from ORT's by ~1e-6 and flips the odd value across a quantisation boundary.
The earlier small-model suite still passes (all ≤ 1.3e-6).

## Frame times

`MODELDIVE_BENCH=60..100 snapshot MODEL "Live network"` (1440×900 points, ×2), after the run:

| model | idle frame | hover over the maps |
|---|---:|---:|
| resnet50 | 4.1 ms | 6.9 ms |
| densenet121 | 4.2 | — |
| convnext_tiny | 4.3 | — |
| vgg16 | 3.9 | — |
| unet | 3.7 | — |
| r3d_18 | 3.2–5.6 | — |
| resnet18 QOperator / QDQ | 5.7 / 5.4 | — |
| ssdlite (flow style, 1890 nodes) | 1.7 | 6.6 |
| bilstm_text (tape + predictions) | 4.6 | — |
| tiny_transformer (flow, zoomed) | 2.7 | — |

Changes: heat images are built on the worker thread with the node's record (not in the UI frame);
3-D layers keep a bounded sample (8 channels × depth, ≤56 px); the eye's middle (stacks and strip)
is drawn once and then copied back (`Canvas::grab/put`) while nothing in it changes and the pointer
is elsewhere — resnet50 went from 16.4 ms to 4.1 ms. The forward pass and the per-step pass run on
the view's worker thread.

## Still open

- Per-step predictions for bidirectional heads that read `Y_h` are "what the head says about step
  t's state", not a prefix run; non-recurrent sequence nets (TCN) get no per-step lane.
- Pickled models whose `forward` is not a plain chain (residuals, custom code) are rebuilt in
  registration order, which is labelled "assumed" but will compute something else; adaptive
  pooling to sizes other than 1 is refused for pickled models.
- GridSample bicubic, antialiased Resize, tf_crop_and_resize, blocked quantisation, Sequence ops,
  string tensors, com.microsoft Attention-domain ops are still not supported.
- Interaction was verified with synthetic events in off-screen frames, not by a person in a live
  window; trackpad pinch was not exercised (only the wheel).
- convnext_tiny (215 ms) and U-Net (193 ms) are slow: depthwise convolutions run one group at a time.

## Round 3 (2026-11-11): the eight open items

**Live window.** `MODELDIVE_WINDOW_INFO=file` (window place) and `MODELDIVE_GESTURES=file` (steps fed
to the running app), driven by the hidden `modeldive post-events INFO PID "SCRIPT" GESTURES` and
`native/.work/netfix2/live_window.sh`. CoreGraphics events posted with `CGEventPostToPid` were
silently dropped on the test machine (no Accessibility grant) and `screencapture -l` returned the
Stage Manager thumbnail, so the verified path is in-process: mouse steps are real `NSEvent`s sent
through `[NSWindow sendEvent:]` (AppKit's own dispatch to `mouseDown:`/`mouseDragged:`…), wheel and
pinch go to the view's `scrollWheel:`/`magnifyWithEvent:` methods with a stand-in event object (AppKit
cannot make magnify events), and frames are the app's own canvas. macOS does not draw a window it is
not showing (and the display-link tick does not run then), so the hooks draw a frame after each step.
Checked: hover tooltips (lattice, top-5 row at the right edge), drawing on the MLP pad and the re-run,
dropdown open + choice (activation → GELU re-ran), flow wheel zoom (1 → 1.43), drag pan, pinch
+0.6 (×1.82) and −1.4 (×0.25, about the pointer). Bug found and fixed: a pinch with magnification
below −1 made the zoom factor negative (`1 + m`); now `exp(m)`.

**Bidirectional per-step.** `per_step` reruns the whole network on each input prefix when any
recurrent layer is bidirectional (`StepHow::Prefix`; ≤ 96 runs, every k-th step above that, labelled
"rerun on every kth prefix"). Test `bidirectional_prefix_steps_end_on_the_real_output`: the last
prefix equals the real output exactly.

**Pickled whole models.** (a) TorchScript archives: `code/…py` is read and `forward()` interpreted
symbolically (`graph/torch/script.rs`); shape-only checks take the branch that does not raise.
(b) torchvision classes by class path: BasicBlock, Bottleneck, ResNet, InvertedResidual,
MobileNetV2, SqueezeExcitation, Fire, SqueezeNet, _DenseLayer/_DenseBlock/DenseNet, *NormActivation,
Sequential. (c) Anything else non-Sequential is refused with a message and a "Run as a plain chain
anyway" button (CLI `chain=1`). TransformerEncoderLayer / MultiheadAttention are not recognised (→ c).

| vs PyTorch | max abs Δ | relative |
|---|---:|---:|
| pickled resnet18 / mobilenet_v2 / squeezenet1_1 / densenet121 | 2.9e-6 / 4.8e-8 / 4.8e-7 / 1.7e-6 | ≤ 4.4e-7 |
| scripted branches (residual + gated concat) / scripted resnet18 / scripted mobilenet_v2 | 1.5e-7 / 5.7e-6 / 1.8e-7 | ≤ 7.8e-7 |
| pool_zoo / pool_zoo2 (Max/Avg ceil+pad+dilation, LPPool, PixelShuffle/Unshuffle, Adaptive to (5,3), (6,None), Unflatten, Softshrink, ReLU6…) | 7.5e-9 / 0 | |
| custom_residual.pt (custom class) | refused honestly | |

**Sequence CNN view.** TCN/1-D CNNs get their own style: the input, each convolution as a strip
over time (k, d per row), the hovered position's exact reach (found by nudging each input step;
`Network::reach`) drawn on the input and lower layers, and a per-step prediction lane (own output per
position, else prefix runs). Test `causal_reach_of_a_dilated_stack`.

**Speed.** Direct depthwise/narrow-grouped kernel (threaded per output plane), threaded and
vectorised element-wise ops / broadcasting / transposes, one GEMM for MatMul with a shared right
matrix, threaded LayerNorm, allocation-free threaded Resize. Machine load varied wildly (load
average 8–50); same-load comparisons: convnext 1683 → 335 ms and U-Net 1443 → 296 ms at load ≈ 33
(resnet18 45 → 45); at load ≈ 10: convnext 54.7 ms, U-Net 61.4 ms, resnet18 11.9 ms (was 215 / 193 /
10 unloaded).

**Operators** (`test-models/ops_check.py`, 76 single-op models vs onnxruntime, all ≤ 1e-4): Resize
nearest/linear/cubic × 5 coordinate modes × up/down, antialias (taps past the edge read the edge, as
onnxruntime), tf_crop_and_resize with extrapolation, 4 nearest modes; GridSample nearest/linear/
bicubic × zeros/border/reflection × align_corners; blocked Quantize/DequantizeLinear; com.microsoft
FastGelu, BiasGelu, QuickGelu, Gelu, SkipLayerNormalization, FusedConv (Relu/LeakyRelu/Sigmoid),
FusedGemm. half_pixel_symmetric is now computed in double precision (an f32 tie broke differently).

**Tooltips.** Placed beside the pointer on the reading side, flipped near edges, never over the
element described, kept inside the stage (lattice: inside the lattice, off the right panels).
The MLP DRAW panel now hugs the pad at the top of its column.

Not done: Sequence ops, string tensors, com.microsoft Attention; per-step lane for sequence
transformers in the UI (the engine computes it: `modeldive steps`); vgg16.onnx was not present to
re-measure. Frame times under the load of this session: Overview 8.6–10 ms, Live views 7–30 ms —
not comparable to the earlier 4 ms table.

## Leftovers (2026-11-11)

- **seq_classifier tape showed `<pad>` everywhere**: the vocabulary (`<pad>`, `<space>`, a–z…) was
  taken for a word vocabulary because `<pad>` is longer than one character, so every word was
  unknown → id 0. Special entries (`<…>`, `[…]`) no longer count; spaces map to `<space>`/`▁`/`␣`.
  Test `character_vocab_with_special_entries_tokenizes_by_character`; snapshot
  `native/.work/leftovers/seq_classifier.png` reads "the quick brown fox…".
- **MLP lattice tooltip**: the hovered node (and its class label) is now an avoid-rect for the
  tooltip, so near the right edge the tip steps around the node instead of covering its
  neighbours (`mlp_tip.png`).
- **Per-step lane for sequence transformers**: Live network runs `per_step` for transformers too
  and draws a PER STEP lane under the flow drawing (token above each step, top class coloured by
  confidence, a confidence trace). Exported transformers frozen to their traced length cannot run
  shorter prefixes, so `per_step` now falls back to *padded* prefixes (full length, steps after t
  set to the vocabulary's pad/space token): `StepHow::PaddedPrefix` (`transformer_lane.png`).
- **Pickled nn.TransformerEncoder / TransformerEncoderLayer / MultiheadAttention**: known forward()
  (post- and pre-norm, ReLU/GELU, packed in_proj) built as MatMul/Softmax nodes; a Sequential with
  a known forward keeps every step's output ([T, C]) instead of assuming the last step. Parity vs
  PyTorch: pickled_transformer 3.6e-7, pickled_transformer_prenorm 3.6e-7. Whole pickled LSTM/GRU
  models only exist inside custom classes (an LSTM returns a tuple, so it cannot sit in a
  Sequential); those are still refused honestly — forward() is not in the file.
- **Sequences and strings**: `Tensor::items` carries an ONNX sequence or string payload.
  SequenceConstruct/At/Insert/Erase/Length/Empty, SplitToSequence (scalar, list, keepdims=0),
  ConcatFromSequence (concat/new_axis), SequenceMap, Loop with a sequence carried, string
  Constants, StringNormalizer, string Equal, LabelEncoder (str↔num), CategoryMapper, Cast to/from
  text, and com.microsoft Attention (plain, unidirectional, mask_index): 15 new cases in
  `ops_check.py`, all exact or ≤7e-7 vs onnxruntime (91/91 ok). Not covered: string *initializers*
  (only Constant nodes carry strings), Attention with past/present state or extra bias inputs.
- **vgg16** regenerated (553 MB): parity 5.96e-7 abs / 3.4e-6 rel, 46 ms; measured, then deleted.
- **Frame CPU time**: `MODELDIVE_BENCH=N` now reports thread-CPU and wall min/median per frame and
  an Overview baseline from the same process (see app-2026-11-06.md for the table).
