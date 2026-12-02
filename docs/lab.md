# llm-diving: a weight-only analysis laboratory

`llm-diving` is the static-analysis part of ModelDive (`modeldive.lab`). It asks one question:

> What mathematical mechanisms, stored mappings, shared structures and unresolved components can be
> identified from model weights and an architecture description, **without running the model**?

It is a laboratory for testing that question. It does not claim to separate "intelligence" from
"knowledge". Whether such a separation exists is a hypothesis; this tool produces measurements and
labelled hypotheses that bear on it, with their assumptions attached.

## The execution boundary

The laboratory never instantiates or executes the model whose weights it reads.

| Done | Never done |
|---|---|
| Read safetensors headers, tensors and JSON configuration | Build a model object, call `forward` or `generate`, run a pipeline |
| Decompose matrices; multiply weights by other weights | Use prompts, datasets, activations, logits or gradients |
| Multiply a matrix by random vectors to sketch its spectrum | Pass vectors through the model's nonlinearities |
| Read vocabulary entries to label rows | Tokenise text and run it |
| Difference two checkpoints | Train or fine-tune anything |

Random sketch vectors are numerical probes of one matrix. They are not inputs to the model and say
nothing about its behaviour.

The modules of `modeldive.lab` import NumPy, the safetensors header reader, Pydantic, Typer and PyYAML.
They do not import PyTorch, transformers or any inference engine. `tests/test_lab_boundary.py` checks
this three ways: it parses every module for forbidden imports and calls, and it runs the whole demo in a
fresh interpreter with sockets disabled and confirms no engine was loaded. That is evidence about the
code as written and exercised, not a formal guarantee about third-party libraries.

Other rules:

- **Local and read-only.** Nothing is downloaded. Source checkpoints are opened read-only, and the output
  directory may not be inside a checkpoint folder.
- **No pickle.** `.pt`, `.pth`, `.bin`, `.pkl` and `.ckpt` files are refused; loading one can run code.
- **No code from a model repository** is imported or executed. Adapters are declarative mappings in this
  package.

## Install and first run

```bash
pip install -e ".[lab]"
```

To reproduce the tested environment exactly, install `requirements-lab.lock` first.

```bash
llm-diving doctor
```

```bash
llm-diving demo --out runs/algebra-fixtures
```

The demo builds handcrafted matrices and a hand-wired attention-only model, analyses them, verifies nine
algebraic identities, and writes two reports. It needs no checkpoint.

### First experiment on a real checkpoint

Nothing here downloads a model: point it at one you already have.

1. Inspect it. This reads headers only and takes a fraction of a second even for tens of gigabytes.

   ```bash
   llm-diving inspect /path/to/model --out runs/inventory
   ```

2. Plan a scan. This shows which tensors are selected, how each would be analysed, and the largest
   working set, still without reading tensor data.

   ```bash
   llm-diving plan experiments/structural.yaml
   ```

3. Run it and open `runs/structural/report.html`.

   ```bash
   llm-diving experiments run experiments/structural.yaml
   ```

4. If the checkpoint has a verified adapter, look at selected heads.

   ```bash
   llm-diving circuits /path/to/model --layers 0:2 --heads 0:4 --source-token-ids 0:256 --memory-budget-gib 8 --out runs/circuits
   ```

5. If you have an aligned variant of the same checkpoint, compare them.

   ```bash
   llm-diving compare --base /path/to/base --variant /path/to/variant --provenance experiments/provenance.example.json --out runs/comparison
   ```

Review the "Not analysed, and why" section of each report as carefully as the measurements.

### Ranges

Ranges are half-open: `0:2` means indices 0 and 1. A single number means that one index. A range that
does not fit the checkpoint is an error; nothing is ever selected in its place.

## Outputs

Every run directory holds `manifest.json`, `tensor_inventory.json`, `metrics.jsonl`, `hypotheses.jsonl`,
`unsupported.jsonl`, `resource_usage.json`, `tensor_statistics.csv` and a self-contained `report.html`
(no network, no external scripts). Each line of `metrics.jsonl` is one evidence object:

- `status`: `ok`, `partial`, `approximate`, `undefined`, `unsupported`, `resource_limit`, `invalid`,
  `analyzed_no_match`. These are kept apart: not selected, unsupported, out of budget, invalid input and
  "analysed and nothing matched" are different outcomes.
- `evidence_level`: `exact_metadata`, `numerical_measurement`, `numerical_approximation`,
  `heuristic_hypothesis`, `conditional_algebraic_result`, `unsupported`.
- `method`, `scope`, `assumptions`, `coverage`, `numerical_error`, `omitted_operations`.
- `behavioral_validation`: always `not_performed_by_design`.

Undefined quantities are `null` with an explanation. NaN and infinity are never written as numbers, and
an unsupported result is never turned into zero.

### Labels

A hypothesis carries one of four labels: `association_like_candidate`, `reusable_operation_candidate`,
`shared_candidate`, `unresolved`. They may overlap. Each names the rule that produced it, the
measurements and thresholds used, its assumptions, where it applies and what counts against it.
Thresholds are research settings in the experiment file, not calibrated values. An empty set of
candidates is a valid result.

The laboratory does not output an intelligence or knowledge percentage, a probability that something is
a "reasoning neuron", a safe-to-delete score or an estimate of preserved ability. Norm, rank, sparsity
and centrality are reported as what they are.

## Architecture adapters

| Adapter | State | What it covers |
|---|---|---|
| `generic` | implemented, tested | Any safetensors checkpoint: inventory, statistics, spectra, checkpoint differences. No roles are assigned. |
| `attention_only_reference` | implemented, tested | The constructed attention-only format used by the fixtures. QK, OV and token paths are exact. |
| `llama_dense_decoder` | implemented; tested on fixtures and on SmolLM2-135M | QK, OV, rotary offsets, token-path proxy, composition, paths, induction template. |
| `lfm2_moe_decoder` | implemented; tested on a fixture and on LFM2.5-8B-A1B | **OV**, token-path proxy, OV-to-OV composition and paths, in the attention layers only. **QK is declined**: queries and keys pass through a layer normalization. |
| `gemma4_text_decoder`, `gemma4_unified_text_decoder` | implemented; shapes verified on three real checkpoints | Head layout of the sliding-attention layers. **QK and OV are both declined**: queries, keys and values are normalized inside the head. Global-attention layers (larger heads, shared key/value projections) are not mapped. |
| `qwen3_5_text_decoder`, `muse_glimmer_text_decoder` | implemented; shapes verified on real checkpoints | Head layout. **QK and OV are both declined**: normalized queries and keys, and an input-dependent sigmoid gate on the head's output. |
| `gpt_oss_decoder` | implemented; shapes verified on a real checkpoint | Head layout. **Declined**: biases on every projection and learned attention sinks. |
| Vision, audio, diffusion, other decoders | not implemented | Generic inventory and statistics only. |

An adapter is a declarative entry written by reading the attention forward pass of a named reference
file; the release, file and content hash are recorded in every result. It is selected only when the
configuration names it and every expected tensor has the shape the configuration implies. Similar tensor
names are not taken as evidence. Forcing an adapter with `--adapter` on a different `model_type` marks the
result as user-asserted.

**Why most real architectures get little.** `QK = W_Qᵀ W_K` and `OV = W_O W_V` are the head's maps only
when nothing nonlinear sits between the two matrices. Recent models put a normalization on queries and
keys (LFM2, Gemma 4, Qwen, Muse-Glimmer), on values (Gemma 4), or a gate on the output (Qwen,
Muse-Glimmer). Multiplying through those as if they were identities would produce numbers that describe
no part of the model, so the laboratory declines and says which operation is in the way. That is the
correct result for those architectures, not a missing feature: a weight-only linear circuit does not
exist there.

In architectures where only some layers have attention (LFM2's convolution layers, Qwen's
linear-attention layers), selecting a layer without attention is reported, and a selection with none is
an error.

## Mathematical methods

Vectors are columns. A stored `Linear` weight has shape `[outputs, inputs]`, so `y = W x`.

### Streaming statistics

One chunked pass per tensor, each chunk promoted to the compute dtype and accumulated in float64. Sums
across chunks use exact summation of the per-chunk sums. Reported: counts of finite, NaN and infinite
values, min, max, mean, variance, exact-zero fraction, Frobenius norm, the induced 1 and infinity norms,
and row and column norm summaries. If a tensor contains NaN or infinity, whole-tensor quantities are
`null` with status `invalid`; statistics of the finite values alone are reported separately and labelled.

### Spectra

For singular values `σ_i` of `W`:

```
stable_rank(W)            = ||W||_F^2 / σ_max^2
p_i                       = σ_i^2 / Σ_j σ_j^2
energy_effective_rank(W)  = exp(-Σ_i p_i log p_i)
energy_fraction_k(W)      = Σ_{i≤k} σ_i^2 / ||W||_F^2
```

The effective rank here uses **squared** singular values. That is a chosen definition; other texts use
the unsquared values and get a different number.

A planner decides, before allocating, whether a dense SVD fits half the memory budget. If so the whole
spectrum is computed in float64. If not, a randomized range finder (Halko, Martinsson and Tropp) computes
the leading values through chunked matrix products, and the result is marked partial:

- The effective rank is **not reported**. It needs every singular value, and renormalising the leading
  ones would understate it.
- `tail_energy_fraction` is `1 - ||QᵀW||_F² / ||W||_F²`, the energy outside the sketch. Given the
  Frobenius norm from the statistics pass this is exact, and it is the check on the approximation.
- Sketch size, oversampling, power iterations requested and done, and the seed are recorded.

The cap on passes over a tensor's data is hard. If it leaves no room for the requested power iterations,
fewer are done and the result is `partial`; with fewer than two passes left the result is `resource_limit`.
A matrix that fits neither path returns `resource_limit`. It is never loaded regardless.

`numerical_rank` counts singular values above `max(m, n) × ε × σ_max`, where `ε` is the spacing of the
*stored* format (`2^-7` for BF16, `2^-10` for FP16, `2^-23` for FP32). It is a count above a stated
threshold, not an algebraic rank.

Power iteration gives an estimate of `σ_max` from below. Upper bounds that hold in real arithmetic are
`||W||_F` and `sqrt(||W||_1 ||W||_∞)`; the smaller is reported, evaluated in double precision without
outward rounding, and labelled as a numerical evaluation rather than a certificate.

A single matrix's spectrum depends on its coordinates. Some changes that leave the network's function
untouched alter it (see Symmetry).

### Circuits

For a bias-free head,

```
QK = W_Qᵀ W_K        (a bilinear form: how a query-side vector is matched against a key-side vector)
OV = W_O W_V         (a linear map: what is written when a position is attended to)
```

Both have inner dimension equal to the head size `d`, so their nonzero singular values are computed from
the head-sized factors: with thin QR factorisations `A = Q_a R_a` and `Bᵀ = Q_b R_b`, the singular values
of `A B` are those of the `d × d` matrix `R_a R_bᵀ`. The model-width-squared product is never formed.

With a validated rotary convention, for key position `q` and query position `p`,

```
QK(p, q) = W_Qᵀ R_pᵀ R_q W_K / sqrt(d)
```

where `R_pᵀ R_q` is a rotation by the offset `q - p` (coordinate `i` paired with `i + d/2`, angle
`offset × base^(-2i/d)`, as in the reference implementation). The rotation sits between the two factors,
so the spectrum generally changes with the offset. No attention probabilities are computed.

For the attention-only reference model, with `E` of shape `[d_model, vocab]` and `U` of shape
`[vocab, d_model]`,

```
T = U W_O W_V E,      T[i, j] = coefficient of the isolated path from source token j to output coordinate i
```

`T` is scanned column by column for chosen source tokens over the whole destination vocabulary in one
pass; the `vocab × vocab` matrix is never built. For each source: the diagonal entry, the margin
`T[j, j] - max_{i≠j} T[i, j]`, the signed top and bottom entries, and the share of absolute mass in the
top entries.

For any deep model the same product is named `embedding_unembedding_projection_proxy` and lists what it
omits: normalization, the attention pattern, contextual states, every other layer, and the feed-forward
blocks. It is not a prediction of output. A positive margin describes one column of one coefficient
matrix; it does not show the model copies anything. Token pieces label rows; they are fragments, not facts.

### Scratch-backed sketching

When even the sketch's long factor (`long side × sketch size` doubles) exceeds the memory budget, that
factor is kept in a file counted against `--scratch-budget-gib` and worked on in blocks of rows. It is
orthonormalised out of core by Cholesky QR applied twice: the small Gram matrix `YᵀY` is accumulated in
blocks, factorised, and its triangular factor divided out block by block. The plan reports this mode as
`streaming_scratch` with the bytes it will use, the scratch files are removed afterwards, and the peak is
recorded in `resource_usage.json`. The shorter side's factors must still fit in memory. Differences of
two checkpoints are not sketched this way.

### Accelerated backends

`backend: auto | mps | cuda` in an experiment file sends the large matrix products of stored blocks with
probe matrices to a GPU through PyTorch. PyTorch is imported in `backends.py` only, as a matrix-product
library: a test restricts what it may touch to devices, tensors made from arrays, and `matmul`. GPU
products are float32 (the Apple GPU has no float64) and results record that. If the device is missing the
CPU is used and the reason is recorded. The default is the CPU, and with it PyTorch is never imported.

### Packed weights

MLX affine-quantised layers (a packed `uint32` weight with `scales` and `biases`) are decoded as
`q × scale + bias` by ModelDive's decoder, which is checked bit for bit against a reference packer for 2
to 8 bits. Such a tensor appears with dtype `MLX_Q<bits>` and a note in every result that the values are
dequantised and the precision before quantisation is not recovered. Its numerical-rank threshold uses
`2^-bits`. Packed weights without the companion tensors, GGUF files and other quantised formats are
inventoried and skipped.

### Composition

```
composition_ratio(A, B) = ||M_B M_A||_F / (||M_B||_F ||M_A||_F)
```

computed for an earlier head's OV against a later head's OV (`ov_to_ov`), keys (`ov_to_key`) and queries
(`ov_to_query`), again through head-sized factors. A zero denominator gives `null`. Two unrelated random
maps already give a ratio near `1/sqrt(d_model)`, which is reported as the baseline to compare with.
**Longer paths.** `paths` extends this to chains of up to six heads in strictly later layers,
`||OV_n … OV_1||_F / Π ||OV_i||_F`, with baseline `d_model^(-(n-1)/2)`. Each link stays as its head-sized
factors, so a chain costs only head-sized products.

Kinds that involve QK are `null` for architectures whose QK is declined, and composition as a whole is
declined where OV is.

This is geometric compatibility. It is not causal importance, observed communication, or evidence that a
head can be removed. When the number of pairs exceeds the cap, a seeded random sample is examined and the
coverage is stated; no screening heuristic is trusted to rank the rest.

### Templates

Declared patterns compared with a matrix in its stored coordinates: identity, scaled identity,
permutation, projection, sparse association, and block separation. For a declared basis `P` and intended
map `A`,

```
relative_residual = ||M P - A||_F / ||A||_F
```

with `A = 0` handled separately (the absolute residual is given and the relative one is `undefined`).
A fit means resemblance in those coordinates. Two matrices with identical singular values can fit
different templates or none, and are labelled accordingly; the spectrum alone never assigns a label.

### Induction-like prerequisites (experimental)

For a pair of heads A (earlier) and B (later), three static numbers:

- **P1**, A prefers the previous position: `trace(R_o W_K W_Qᵀ) / sqrt(d)`, the score between a query and
  key holding the same isotropic vector at offset `o`, is largest at `o = -1` within `-4 … 1`.
- **P2**, B's keys read A's output: the K-composition ratio is at least a configurable multiple of the
  random baseline.
- **P3**, B's output copies: for at least a configurable share of sampled source tokens, the token's own
  coefficient is the largest in its column of the token-path matrix.

A pair meeting all three is labelled `reusable_operation_candidate` under the rule
`template.induction_like_static_prerequisites`, with the statement that this is not evidence the model
performs induction. Attention patterns depend on inputs and are not computed; P1 assumes isotropic
vectors; everything between the heads is omitted. Where QK is declined, P1 and P2 are "not determinable"
and the pair is `unresolved`.

### Symmetry

Implemented and tested function-preserving transformations:

- **Hidden-unit permutation**: rows of `W1` and its bias, and the matching columns of `W2`.
- **Positive rescaling**: `W1' = D W1`, `W2' = W2 D⁻¹` for positive diagonal `D`. Valid for ReLU, which
  satisfies `f(a x) = a f(x)` for `a > 0`. Refused for GELU, SiLU and gated feed-forward blocks.
- **Value-basis change**: `W_V' = S W_V`, `W_O' = W_O S⁻¹`, which leaves `OV` unchanged.

Each measurement is declared invariant, equivariant or coordinate-dependent under each. A single
matrix's singular values are invariant under permutation and coordinate-dependent under rescaling; the
product `W2 W1` is invariant under both. A coordinate-dependent number changing is correct behaviour.
No canonical ordering of units is assumed: when correspondence cannot be recovered it is reported unknown.

### Checkpoint comparison

Alignment is checked before anything is interpreted: tensor names, shapes, structural configuration and
tokenizer files. The result is one of:

- `rejected`: shapes differ, or nothing is shared.
- `alignment_unverified`: a raw coordinatewise difference is computed and carries no interpretation.
- `aligned_by_assertion`: structure matches and the provenance manifest asserts a common origin and
  vocabulary. A hidden permutation of units cannot be excluded from weights alone, and the report says so.

For aligned base `θ₀` and variant `θ_v`, per stored tensor `G`, with both sides promoted to float64
**before** subtraction:

```
δ_G                      = θ_v,G - θ₀,G
local_relative_change_G  = ||δ_G||_F / ||θ₀,G||_F          (undefined when the base tensor is zero)
update_energy_share_G    = ||δ_G||_F² / Σ_H ||δ_H||_F²     (undefined when the checkpoints are identical)
```

The partition `H` is the stored tensors, each counted once.

**Declared permutations.** A provenance manifest may list reorderings of the variant's units
(`{"order": [...], "rows_of": [names], "cols_of": [names]}`). They are validated against the shapes they
act on and undone before differencing, so a shuffled layer no longer looks like a large change. They are
the user's declaration and are recorded as not verified from the weights.

**Structure of a change.** `--delta-structure N` sketches the N largest changes: leading singular values,
how many directions hold 90% of the captured change, and `subspace_overlap_with_base`, the share of the
change's captured energy lying in the base's leading input directions (1 if wholly within them, about
`r / columns` if unrelated). Only leading directions are examined, so a full rank is not claimed. With two variants of one base,

```
update_contrast_G = r_G - k_G
```

is reported as a `relative_training_update_contrast` and only when both comparisons are aligned. It says
where two training runs spent their change relative to each other. It is not reasoning content:
optimiser, data volume, reparameterisation and what the base could already do all move it.

### Bounds

Restricted theorems only, on a declared abstract domain `||x||₂ ≤ B`. No inputs are sampled.

*Linear layer.* `||δW x||₂ ≤ ||δW||₂ ||x||₂ ≤ B ||δW||₂`, by the definition of the spectral norm.

*Two-layer bias-free ReLU network* `f(x) = W₂ ReLU(W₁ x)`, with both matrices changed. Write
`W₁' = W₁ + δ₁`, `W₂' = W₂ + δ₂`. Then

```
f'(x) - f(x) = W₂ [ReLU(W₁'x) - ReLU(W₁x)] + δ₂ ReLU(W₁x) + δ₂ [ReLU(W₁'x) - ReLU(W₁x)]
```

ReLU is 1-Lipschitz, so `||ReLU(W₁'x) - ReLU(W₁x)|| ≤ ||δ₁ x|| ≤ B ||δ₁||`, and since `ReLU(0) = 0`,
`||ReLU(W₁x)|| ≤ ||W₁ x|| ≤ B ||W₁||`. Taking norms and using submultiplicativity:

```
||f'(x) - f(x)||₂ ≤ B ( ||W₂|| ||δ₁|| + ||δ₂|| ||W₁|| + ||δ₂|| ||δ₁|| )
```

The last term is the joint effect of changing both matrices. Adding the two single-edit bounds omits it.

**Certified evaluation.** With `certified=True` (always used by the `static_perturbation` experiment)
the result is a certificate for the weights exactly as stored. Stored floats are exactly representable as
doubles, each floating-point operation is moved one representable number outward, and the Frobenius norm
is inflated by the summation error bound `γ_n = n u / (1 - n u)`, `u = 2^-53`, for a sum of `n`
non-negative terms (Higham, *Accuracy and Stability of Numerical Algorithms*, ch. 4). Tests check these
against exact rational arithmetic. Certified bounds use `||W||_F` as the upper bound on `||W||_2`, which
is valid and often loose by a large factor.

**Virtual edits.** `static_perturbation` scales or zeroes selected tensors *virtually*: nothing is
written. It reports the norms before and after and a certified bound on the norm of the change, and with
a declared `domain_radius` the linear bound. Declared pairs `f(x) = W2 act(W1 x)` get the two-layer bound
only when bias-free and ReLU. These are changes to static maps, not behavioural ablations.

Every bound result states its theorem, domain, assumptions, constants and scope (local to those layers,
not the model). Biases, GELU, SiLU, routing, attention and normalization return `unsupported_bound`. The
value is a double-precision evaluation of a valid inequality without outward rounding, so it is labelled
as not certified. A large bound is uninformative, not reassuring, and no bound here means "capability
preserved".

## The candidate map and the split proposal

`llm-diving map` labels every selected attention head and feed-forward neuron from measurements in token
coordinates, by explicit rules with configurable thresholds:

- a head is a `reusable_operation_candidate` (rule `map.copying_output`) when, for at least half the
  sampled source tokens, the token's own coefficient is the largest in its column of the token-path matrix;
- a head is an `association_like_candidate` (rule `map.concentrated_non_copy_mapping`) when its columns
  have one destination far above the rest (median peak over root-mean-square at least 12, against about
  4.6 for a column with no structure) and it is not copying;
- a neuron is an `association_like_candidate` (rule `map.neuron_token_to_token`) when both its reading
  direction (a row of the input projection, through the embedding) and its writing direction (a column of
  the output projection, through the unembedding) have one token far above the rest. The neuron's gate is
  not crossed: the two directions are described separately.

Everything else is `unresolved`. On SmolLM2-135M, over all 270 heads and 46,080 neurons, the map labels
one head as copying and 125 neurons as association-like; the rest are unresolved, and the median neuron
sits at the structureless baseline. The labelled neurons include readable links (`would` to `will`,
`where` to `when`, Latin letters to Arabic ones). That is what static rules of this kind find: a few
legible components and a large unresolved remainder. Neurons are mapped for the Llama-style adapter only.

`llm-diving split` takes a base and two variants trained from it, assigns every unit of weight (a row of
a matrix) to the update that moved it more, and writes test checkpoints derived from a target: one with
each side's units put back to base values, and two random controls with the same number of units. The
library also builds checkpoints that are linear combinations of aligned checkpoints (for example a jointly
trained model minus one update), with shuffled-update controls, and reports the cosines between updates.
None of this runs a model.

Whether any of this means anything is tested by behaviour in `research/separation/`, which is outside the
laboratory. On one small model (SmolLM2-135M) the result is:

- **Supported:** stored facts and procedures are separable as low-rank directions in the feed-forward
  weights. Subtracting a direction learned from invented facts takes the untouched base's recall of real
  capitals from 100% to 2%, while it still answers the same question from a fact supplied in the prompt
  (95%), and in-context copying, agreement and plain-text loss do not move. A rule direction and a
  same-size shuffled control do nothing. It replicates across seeds, and a direction found by 35 steps of
  unlearning on 26 facts removes 25 held-out ones as well.
- **Not supported:** a division of the weights into a knowledge part and an ability part. Rows ranked as
  fact-specific are no better than random rows, the neurons this laboratory's static map labels do not
  locate the direction, there is no single direction for all knowledge, and training a procedure damaged
  stored facts.

See that directory's README for every number and for what the result does not show.

## Resources

`--memory-budget-gib` is the budget for analysis arrays. Chunks are sized at a sixteenth of it (capped at
256 MiB), and the planner declines work whose arrays would exceed half of it. Tensor data is reached
through read-only memory maps a slice at a time. Reported memory is the process's resident size sampled
between analyses; it includes whatever mapped file pages the OS chose to keep. The file-backed page cache
is the OS's to manage, so physical memory is not strictly enforced on any platform.

Results are cached under `cache/` in the run directory, keyed by what was analysed, the algorithm
version, the options and the seed. By default the key binds to file metadata (path, offset, size,
modification time); `content_hash: true` binds it to a SHA-256 of the analysed tensors' bytes, which costs
one extra pass. Files are written atomically, a half-written cache entry is recomputed, and an
interrupted run resumes from what finished.

## What is and is not implemented

| Area | State |
|---|---|
| Header validation, shard index, path guards, pickle refusal | implemented, tested |
| Inventory with component inference, declared tied aliases, quantization detection | implemented, tested |
| Streaming statistics, nonfinite policy | implemented, tested |
| Dense and randomized spectra with planner and pass cap | implemented, tested |
| Scratch-backed sketching | implemented, tested on a matrix forced out of memory by a small budget; not exercised at real scale |
| Accelerated backend (MPS, CUDA) for matrix products | implemented; tested on Apple MPS; CUDA untested |
| Operators: stored views, products, differences, transposes | implemented, tested |
| Adapters: Llama, LFM2-MoE, Gemma 4, Qwen 3.5, Muse-Glimmer, gpt-oss, reference | implemented, tested; what each allows is in the adapter table |
| QK/OV spectra, rotary offsets, token paths | implemented, tested |
| Composition ratios and paths of up to six heads | implemented, tested |
| Templates and candidate rules; induction-like prerequisites | implemented, tested (induction is experimental) |
| Symmetry transformations; value-basis audit as an experiment type | implemented, tested |
| Checkpoint comparison, alignment, declared permutations, update contrast | implemented, tested on fixtures |
| Rank and subspace structure of changes | implemented, tested on fixtures |
| Restricted bounds, certified (outward-rounded) | implemented, tested against exact rational arithmetic |
| Virtual edits and bounds as an experiment type | implemented, tested |
| MLX affine-quantised weights | implemented, tested |
| Experiment runner, cache, resume, reports | implemented, tested |
| Resolver-generated lockfile | `requirements-lab.lock`, made with `uv pip compile` |
| Circuits through normalization or gates | **not possible statically**, and declined (see the adapter table) |
| Gemma 4 global-attention layers | **not mapped**: different head size and key/value sharing |
| Scratch-backed sketches of checkpoint differences | **not implemented** |
| GGUF and other quantised formats | **not implemented**: the lab reads safetensors only |
| Tighter certified spectral norms than the Frobenius norm | **not implemented** |
| ReLU permutation and rescaling audits on real checkpoints | library and demo only: no supported real architecture uses a bias-free ReLU feed-forward block |
| Vision, audio and diffusion adapters | **not implemented** |

## What was actually run

- The test suite in `tests/test_lab.py` and `tests/test_lab_boundary.py` (50 tests), on macOS arm64,
  Python 3.12, against handcrafted fixtures only.
- `llm-diving demo`: nine algebra checks pass.
- SmolLM2-135M (BF16, Llama-style): `circuits` on layers 0:2, heads 0:3, sixteen source tokens, three
  rotary offsets, composition.
- LFM2.5-8B-A1B (17 GB, BF16):
  - a structural scan of five tensors including the 128,000 × 2,048 embedding, 8 GiB budget; the embedding
    was sketched and reported `partial` because the pass cap left no room for a power iteration;
  - `circuits` on layers 0:11, heads 0:2 with the `lfm2_moe_decoder` adapter: OV spectra, token-path
    proxies and OV-to-OV composition for the attention layers (2, 6, 10), QK declined, the eight
    convolution layers reported as having no attention. About 8 seconds, 1.2 GB resident.
- Adapter detection and shape verification on Gemma 4 (three checkpoints), Qwen3.8-27B, Muse-Glimmer-30B
  and gpt-oss-20b: layouts verified, circuits declined as documented.

Checkpoint comparison, permutations, delta structure, scratch-backed sketching and virtual edits were run
on fixtures only. No checkpoint above 50 billion stored parameters was available, so that scale is
designed for and not demonstrated. Linux and CUDA were not tested.

## References

These are implementation and research references. None is evidence that a universal separation of
mechanism from stored content exists.

- [R1] Hugging Face, Safetensors documentation. https://huggingface.co/docs/safetensors/index
- [R2] Hugging Face, Safetensors metadata parsing. https://huggingface.co/docs/safetensors/metadata_parsing
- [R3] Elhage et al., A Mathematical Framework for Transformer Circuits (2021). https://transformer-circuits.pub/2021/framework/index.html
- [R4] Navon et al., Equivariant Architectures for Learning in Deep Weight Spaces (ICML 2023). https://arxiv.org/abs/2301.12780
- [R5] Ilharco et al., Editing Models with Task Arithmetic (ICLR 2023). https://arxiv.org/abs/2212.04089
- [R6] Hugging Face, Torch shared tensors. https://huggingface.co/docs/safetensors/torch_shared_tensors
- [R7] Hugging Face Transformers, reference Llama implementation, as shipped in release 5.19.0 (file hash above).
- [R8] Transformer Circuit Exercises (2021). https://transformer-circuits.pub/2021/exercises/index.html
- [R9] PyTorch `torch.load` documentation and its serialization warning. https://docs.pytorch.org/docs/stable/generated/torch.load.html
- Halko, Martinsson and Tropp, Finding Structure with Randomness (2011). https://arxiv.org/abs/0909.4061
