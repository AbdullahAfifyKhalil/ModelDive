# Math view round two notes (2026-11-25)

- Mamba-2 SSD duality (Dao & Gu 2024, arXiv 2405.21060): with scalar decay a_t the scan equals y = (L ∘ C Bᵀ) x, L_ts = Π_{s<i≤t} a_i; used as the independent check of `ssd_scan`.
- Gated DeltaNet (arXiv 2412.06464): S_t = α_t S_{t−1}(I − β_t k kᵀ) + β_t v kᵀ; checked against the explicit product of transitions.
- RWKV-4 WKV: the recurrent form needs a running max p for stability; the direct sum is the reference.
- ALiBi slopes for non-power-of-two heads follow the reference code: series for the lower power of two, then every other slope of the 2× series.
- DeepSeek-V3 routing: the bias b only affects selection; gates use σ(u) normalised over the chosen set, times routed_scaling_factor.
- Burgers exact shock u = c − a tanh(a(x − ct)/(2ν)) is the standard PINN sanity field; residual by central differences ~1e-5.
- PyTorch AdamW: w ← w(1 − lr·λ); m, v EMA; w ← w − (lr/bc1) m / (√v/√bc2 + ε). Note ε is added after dividing √v by √bc2, matching the engine.

- Engine ALiBi (round two) added +m_h·j, a row-constant shift of −m_h(i−j) that matches only after a plain softmax. Superseded in round three: the engine now adds −m_h(i−j) (`model::alibi_bias`), the same form the step-through writes, so the two agree with or without a sink logit (see the ALiBi + sinks note below).
- The engine records `trace.mixed` before the output gate; the step-through keeps that stage ungated and adds a "gate" stage.
- GIF LZW code-width change: the decoder widens once its table holds 2^w entries; the encoder, one entry ahead, widens when its next code exceeds 2^w. Output decoded by Pillow 12.3 (all frames).

## Round three (2026-11-25)

- ALiBi + sinks: HF `build_alibi_tensor` (Bloom) returns slopes·arange(k), added to scores (+m·j); llama.cpp's KQ mask holds −|p_q − p_k| and `ggml_soft_max_ext` multiplies it by the head slope, so −m|i−j|. The two agree only after a plain softmax (row shift); with a sink logit in the denominator they differ. The engine now uses −m(i−j) (identical to llama.cpp for causal rows); checked by hand-computed probabilities (difference of the old form > 1e-2 on the test row). Checked from knowledge of the two sources; neither was re-downloaded (no network).

## Round five (2026-11-25)
- Gemma 4 (transformers 5.19 `Gemma4TextConfig`, PLE + `enable_moe_block`): router reads RMS(h')⊙s/√d, softmax, top-k renormalised × per-expert scale; experts read their own pre-norm; output N₁(dense)+N₂(experts) before the block post-FF norm; per-layer input z = (RMS(P e/√d) + √w E[id])/√2, h += N(W_p(φ(W_g h)⊙z)). Tiny fixture matches torch logits 3.6e-7.
- WavLM gate (Chen et al. 2022): g = σ(Σu₀..₃)(σ(Σu₄..₇)·c_h − 1) + 2 scales the bucketed bias per head and query.
- BEiT relative bias: index (Δy+gh−1)(2gw−1)+(Δx+gw−1), three extra entries for cls rows/columns.
- Weight what-if is exact (not first order): W + δ e_r e_cᵀ applied in every product of that matrix, all later layers rerun from the written-out blocks.
- LoRA lab: softmax over target rows plus one log-sum-exp entry for the rest is exact for the row probabilities, so the tape cross-entropy equals the full-vocabulary loss.
