//! The glossary: the technical words the app uses, each with a one-line definition, a longer
//! scientific explanation, a formula where there is one, related words, and a small looping
//! animation drawn for its family of ideas.
//!
//! - `TERMS`: the table. Names and texts are marked for translation (`mark`) and translated
//!   where they are drawn; acronyms (GGUF, RoPE…) are left as they are.
//! - `find_terms(text)`: where glossary words occur in a text (in the interface language or in
//!   English), so a view can underline them.
//! - `term_card(ui, anchor, term, t)`: the floating card for a hovered word.
//! - `animate(ui, rect, anim, t)`: the looping picture for a family of terms.

use crate::lang::{mark, tr, tr_dyn};
use std::sync::{OnceLock, RwLock};

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::motion::{self, arrow, ease, hash01, looped, pulse, wave, Ease, Path};
use modeldive_ui::{Font, Ui};

// The night palette of the stage.
pub const BG: u32 = 0x07080b;
pub const PANEL: u32 = 0x0d0f13;
pub const INK: u32 = 0xe9e7e0;
pub const MUTED: u32 = 0x7b7a74;
pub const ORANGE: u32 = 0xf08a4b;
pub const TEAL: u32 = 0x2fd0b0;
pub const BLUE: u32 = 0x5aa0ff;
pub const PINK: u32 = 0xe0558a;
pub const GOLD: u32 = 0xf2d14b;
pub const PURPLE: u32 = 0xa98bff;

pub fn c(v: u32) -> Color {
    modeldive_ui::scene::hex(v)
}

pub fn white(a: f32) -> Color {
    modeldive_ui::scene::glow(a)
}

/// The families of pictures the glossary draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anim {
    Tokens,
    Embed,
    Softmax,
    Attention,
    Heads,
    Cache,
    Residual,
    Norm,
    Rotary,
    Mlp,
    Activation,
    Experts,
    Sampling,
    Curve,
    Quant,
    File,
    Lens,
    Patch,
    Sparse,
    Spectrogram,
    Patches,
    Kernel,
    Pool,
    Recurrent,
    Gate,
    Diffusion,
    Bottleneck,
    LowRank,
    Window,
    Speed,
    Bench,
    Train,
    CrossAttention,
    /// σ falling over the timesteps, with a few steps picked on the curve.
    Schedule,
    /// Two predictions and the guided one pushed past the conditional.
    Guidance,
    /// A U of stages with skip connections across.
    UShape,
}

pub struct Term {
    pub id: &'static str,
    pub name: &'static str,
    pub anim: Anim,
    pub short: &'static str,
    pub long: &'static str,
    pub formula: &'static str,
    pub related: &'static [&'static str],
}

const fn t(id: &'static str, name: &'static str, anim: Anim, short: &'static str, long: &'static str, formula: &'static str, related: &'static [&'static str]) -> Term {
    Term { id, name, anim, short, long, formula, related }
}

use Anim::*;

pub const TERMS: &[Term] = &[
    // ---- text ----
    t("token", mark("Token"), Tokens, mark("A piece of text the model reads or writes as one unit: a word, part of a word or a symbol."), mark("Language models never see letters directly. Text is cut into tokens from a fixed vocabulary, each token becomes an integer id, and the model predicts one token id at a time."), "text → [t₁, t₂, …, tₙ],  tᵢ ∈ {0 … V−1}", &["tokenizer", "vocabulary", "bpe", "embedding"]),
    t("tokenizer", mark("Tokenizer"), Tokens, mark("The program that cuts text into tokens and turns tokens back into text."), mark("A tokenizer is trained before the model, on a large text corpus. It is a deterministic algorithm with a vocabulary and merge rules; the model is tied to it and cannot use another one."), "encode(text) → ids,  decode(ids) → text", &["token", "bpe", "sentencepiece", "special_token"]),
    t("vocabulary", mark("Vocabulary"), Tokens, mark("The fixed list of every token a model knows."), mark("The vocabulary size V sets the height of the embedding table and the width of the output layer. Larger vocabularies make sequences shorter but cost parameters in both."), "V = |vocabulary|", &["token", "embedding_table", "lm_head"]),
    t("bpe", "BPE", Tokens, mark("Byte-pair encoding: a tokenizer built by repeatedly merging the most frequent pair of symbols."), mark("BPE starts from single bytes and learns merges such as \"t\"+\"h\" → \"th\" from a corpus. Frequent words become one token; rare words are spelled out from smaller pieces, so no text is ever unknown."), "repeat: (a, b) = most frequent pair; replace a b → ab", &["tokenizer", "sentencepiece", "token"]),
    t("sentencepiece", "SentencePiece", Tokens, mark("A tokenizer library that treats text as raw characters, spaces included, using BPE or a unigram model."), mark("SentencePiece marks spaces with ▁ so text can be split and rejoined without language-specific rules. Its unigram mode keeps the segmentation with the highest probability under a learned token distribution."), "argmax over segmentations  Π p(piece)", &["bpe", "tokenizer"]),
    t("special_token", mark("Special token"), Tokens, mark("A reserved token with a control meaning, such as start of text, end of turn or padding."), mark("Special tokens are never produced by splitting ordinary text. Chat models use them to mark who is speaking and when to stop; generation ends when the end token is sampled."), "<|im_start|>, <|endoftext|>, <s>, </s>", &["chat_template", "token"]),
    t("chat_template", mark("Chat template"), Tokens, mark("The text format that turns a conversation into the exact token sequence the model was trained on."), mark("Instruction-tuned models expect roles and turns wrapped in special tokens. Using the wrong template still produces text, but quality drops because the model sees an unfamiliar format."), "", &["special_token", "fine_tuning"]),
    t("context_window", mark("Context window"), Window, mark("The longest sequence of tokens the model can look at in one go."), mark("Attention compares every position with every earlier one, so memory and time grow with length. Positional encodings are trained up to a length; beyond it quality usually collapses unless the positions are rescaled."), "cost(attention) ∝ n²", &["kv_cache", "rope", "attention"]),
    // ---- embeddings ----
    t("embedding", mark("Embedding"), Embed, mark("A list of numbers (a vector) that stands for a token, a position or a whole input."), mark("Each token id selects one row of the embedding table. Training places tokens used in similar ways near each other, so directions in this space come to carry meaning."), "x = E[t],  x ∈ ℝᵈ", &["embedding_table", "hidden_size", "cosine_similarity"]),
    t("embedding_table", mark("Embedding table"), Embed, mark("The matrix with one learned vector per vocabulary token."), mark("It has V rows of width d. Reading it is a lookup, not a multiplication. The same kind of matrix, transposed, often turns the last hidden state back into scores over the vocabulary."), "E ∈ ℝ^(V×d)", &["embedding", "tied_embeddings", "lm_head"]),
    t("tied_embeddings", mark("Tied embeddings"), Embed, mark("Using the same matrix to read tokens in and to score tokens out."), mark("With tied weights the output layer is the transpose of the embedding table, which saves V×d parameters. Small models often tie; large ones usually keep two separate matrices."), "logits = h · Eᵀ", &["embedding_table", "lm_head"]),
    t("cosine_similarity", mark("Cosine similarity"), Embed, mark("How closely two vectors point the same way, from −1 to 1."), mark("It compares directions while ignoring length, which suits embeddings: words used alike have high cosine similarity even if their vectors differ in size."), "cos θ = a·b / (‖a‖ ‖b‖)", &["embedding"]),
    t("hidden_size", mark("Hidden size"), Embed, mark("The width d of the vectors that flow through the model."), mark("Every layer reads and writes vectors of this width. It is the main dial of model size together with the number of layers; attention heads split it into equal parts."), "d = heads × head_dim", &["residual_stream", "attention_head", "embedding"]),
    // ---- transformer ----
    t("transformer", mark("Transformer"), Residual, mark("A network built from repeated blocks of attention and feed-forward layers around a residual stream."), mark("Introduced in 2017, the transformer replaced recurrence with attention, letting all positions be processed in parallel during training. Almost every modern language, speech and vision model uses it."), "h ← h + Attn(Norm(h));  h ← h + MLP(Norm(h))", &["attention", "mlp", "residual_stream", "layer"]),
    t("layer", mark("Layer"), Residual, mark("One block of the stack: attention followed by a feed-forward network."), mark("Layers are applied in order, each reading the residual stream and adding its result back. Early layers tend to handle surface form, middle layers meaning, late layers the next-token choice."), "h_{l+1} = h_l + f_l(h_l)", &["transformer", "residual_stream"]),
    t("attention", mark("Attention"), Attention, mark("The mechanism that lets each position gather information from other positions."), mark("Every position emits a query; every position offers a key and a value. Query-key dot products, scaled and passed through softmax, become weights, and the output is the weighted sum of values."), "Attn(Q,K,V) = softmax(QKᵀ/√dₖ) V", &["query", "key", "value", "softmax", "attention_head"]),
    t("self_attention", mark("Self-attention"), Attention, mark("Attention in which the queries, keys and values all come from the same sequence."), mark("In a decoder each token attends to itself and the tokens before it. In an encoder every token can attend to every other token, in both directions."), "Q = XW_Q,  K = XW_K,  V = XW_V", &["attention", "cross_attention", "causal_mask"]),
    t("query", mark("Query"), Attention, mark("The vector a position uses to ask what it is looking for."), mark("The query is the hidden state times a learned matrix W_Q. Its dot product with each key measures how relevant that position is."), "q = h W_Q", &["key", "value", "attention"]),
    t("key", mark("Key"), Attention, mark("The vector a position offers so queries can find it."), mark("Keys are computed with W_K. A high query-key dot product means a strong match; keys of earlier tokens are stored in the KV cache during generation."), "k = h W_K", &["query", "value", "kv_cache"]),
    t("value", mark("Value"), Attention, mark("The information a position hands over when it is attended to."), mark("Values are computed with W_V. Attention mixes the values of all attended positions using the softmax weights, then an output matrix writes the result into the residual stream."), "v = h W_V,  out = Σ αᵢ vᵢ", &["query", "key", "attention"]),
    t("attention_head", mark("Attention head"), Heads, mark("One of several attention mechanisms running side by side in a layer, each in its own smaller space."), mark("The hidden size is split into heads of head_dim dimensions. Each head learns its own pattern, such as looking at the previous token or at a matching name, and the head outputs are concatenated."), "head_dim = d / heads", &["multi_head_attention", "attention", "induction_head"]),
    t("multi_head_attention", mark("Multi-head attention"), Heads, mark("Running several attention heads in parallel and combining their outputs."), mark("Several heads let the layer attend to different positions for different reasons at once. Their outputs are joined and projected back to the hidden size by W_O."), "MHA = Concat(head₁ … head_h) W_O", &["attention_head", "grouped_query_attention"]),
    t("grouped_query_attention", mark("Grouped-query attention"), Heads, mark("Attention where several query heads share one key/value head."), mark("GQA keeps many query heads but fewer key/value heads, shrinking the KV cache by the group factor with little loss of quality. Most recent open models use it."), "group = heads / kv_heads", &["multi_query_attention", "kv_cache", "attention_head"]),
    t("multi_query_attention", mark("Multi-query attention"), Heads, mark("The extreme of grouped-query attention: every query head shares a single key/value head."), mark("MQA makes the KV cache as small as possible and speeds up generation, at some cost in quality compared with separate heads."), "kv_heads = 1", &["grouped_query_attention", "kv_cache"]),
    t("causal_mask", mark("Causal mask"), Attention, mark("The rule that a token may only attend to itself and earlier tokens."), mark("Scores for future positions are set to −∞ before the softmax, so their weights are zero. This lets a decoder be trained on whole sequences while still predicting each token from the past alone."), "sᵢⱼ = −∞ for j > i", &["self_attention", "decoder"]),
    t("attention_pattern", mark("Attention pattern"), Attention, mark("The table of attention weights showing which tokens each token looked at."), mark("For one head it is an n×n matrix whose rows sum to 1. Patterns reveal behaviour such as previous-token heads, induction heads and attention sinks."), "A = softmax(QKᵀ/√dₖ + M)", &["attention", "induction_head", "attention_sink"]),
    t("kv_cache", mark("KV cache"), Cache, mark("Stored keys and values of earlier tokens, so they are not recomputed for every new token."), mark("During generation each new token needs the keys and values of all previous tokens in every layer. Caching them makes each step cost one token's work; the cache grows linearly with context."), "bytes = 2 × layers × kv_heads × head_dim × n × bytes/value", &["grouped_query_attention", "decode", "context_window"]),
    t("flash_attention", mark("Flash attention"), Attention, mark("An exact way of computing attention in tiles that never stores the full n×n score matrix."), mark("It streams blocks of keys and values through fast on-chip memory and keeps a running softmax. Results are identical, while memory traffic, the real bottleneck, drops sharply."), "running max m, running sum ℓ; out ← rescale and add", &["attention", "softmax"]),
    t("sliding_window", mark("Sliding-window attention"), Window, mark("Attention limited to the most recent W tokens."), mark("Each token attends only to a fixed window behind it, so cost grows linearly with length. Stacked layers still pass information further than W, and some models mix windowed and full layers."), "j ∈ [i − W, i]", &["attention", "context_window"]),
    t("cross_attention", mark("Cross-attention"), CrossAttention, mark("Attention whose queries come from one sequence and keys and values from another."), mark("In an encoder–decoder model the decoder's queries read the encoder's output, which is how a translation or a transcript stays tied to its source."), "Attn(Q_dec, K_enc, V_enc)", &["encoder_decoder", "attention", "encoder"]),
    t("encoder", mark("Encoder"), CrossAttention, mark("The part of a model that reads the whole input at once and turns it into vectors."), mark("Encoder layers use attention without a causal mask, so each position sees the entire input. BERT-style models, Whisper's audio side and vision transformers are encoders."), "", &["decoder", "encoder_decoder", "vit"]),
    t("decoder", mark("Decoder"), Attention, mark("The part of a model that produces output one token at a time, looking only backwards."), mark("Decoder layers use a causal mask. GPT-style language models are decoder-only; in an encoder–decoder model the decoder also cross-attends to the encoder."), "p(t_{n+1} | t_1 … t_n)", &["encoder", "causal_mask"]),
    t("encoder_decoder", mark("Encoder–decoder"), CrossAttention, mark("A model with an encoder for the input and a decoder that writes the output while reading it."), mark("The original transformer design, still used for translation and speech recognition: the encoder runs once over the source, then the decoder generates while cross-attending to it."), "", &["encoder", "decoder", "cross_attention"]),
    // ---- residual and norms ----
    t("residual_stream", mark("Residual stream"), Residual, mark("The running vector for each position that every layer reads from and adds to."), mark("Because layers add rather than replace, the stream accumulates contributions from all earlier layers. Interpretability treats it as a shared channel through which components communicate."), "h_L = x + Σ_l f_l", &["residual_connection", "layer", "logit_lens"]),
    t("residual_connection", mark("Residual connection"), Residual, mark("Adding a block's input to its output, so the block learns a change rather than a replacement."), mark("Skip connections let gradients flow straight through deep stacks, which is what makes networks of dozens of layers trainable."), "y = x + f(x)", &["residual_stream", "backpropagation"]),
    t("layer_norm", mark("Layer norm"), Norm, mark("Rescaling a vector to zero mean and unit variance, then applying a learned scale and shift."), mark("Normalisation keeps the numbers in a stable range from layer to layer. It is computed per position over the hidden dimensions."), "y = γ (x − μ) / √(σ² + ε) + β", &["rmsnorm", "pre_norm"]),
    t("rmsnorm", "RMSNorm", Norm, mark("A simpler layer norm that divides by the root mean square, without subtracting the mean."), mark("RMSNorm skips the mean and the bias, which is cheaper and works as well in practice. Llama, Qwen, Mistral and Gemma use it."), "y = γ x / √(mean(x²) + ε)", &["layer_norm", "pre_norm"]),
    t("pre_norm", mark("Pre-norm"), Norm, mark("Normalising the input of each block rather than its output."), mark("In pre-norm transformers the residual stream itself is never normalised, only the copy fed to each block; this makes deep models train stably. A final norm comes before the output head."), "h + f(Norm(h))", &["layer_norm", "rmsnorm", "residual_stream"]),
    // ---- positions ----
    t("positional_encoding", mark("Positional encoding"), Rotary, mark("Information about where a token is in the sequence, which attention alone does not see."), mark("Attention treats its inputs as a set, so order must be added: as learned vectors, fixed sinusoids, rotations (RoPE) or distance biases (ALiBi)."), "", &["rope", "absolute_position", "alibi"]),
    t("rope", "RoPE", Rotary, mark("Rotary position embedding: rotating queries and keys by an angle proportional to their position."), mark("Pairs of dimensions are rotated at different frequencies. The dot product of a rotated query and key then depends only on their distance, which gives relative positions for free."), "q'ₘ = R(mθ) qₘ,  θᵢ = base^(−2i/d)", &["rope_theta", "positional_encoding", "query"]),
    t("rope_theta", mark("RoPE base (theta)"), Rotary, mark("The number that sets how slowly the slowest rotary frequencies turn."), mark("A larger base makes low frequencies turn more slowly, so positions far apart stay distinguishable. Long-context models raise it, for example from 10 000 to 1 000 000."), "θᵢ = base^(−2i/d)", &["rope", "context_window"]),
    t("absolute_position", mark("Absolute position embedding"), Rotary, mark("A learned vector per position, added to the token embedding."), mark("Used by GPT-2, BERT and many translation models. It is simple, but the model cannot handle positions beyond the table it was trained with."), "x = E[t] + P[pos]", &["positional_encoding", "rope"]),
    t("alibi", "ALiBi", Rotary, mark("Attention with linear biases: a penalty on attention scores that grows with distance."), mark("Instead of encoding positions in the vectors, ALiBi subtracts a head-specific slope times the distance from each score, which extrapolates well to longer inputs."), "sᵢⱼ − m·(i − j)", &["positional_encoding"]),
    // ---- feed-forward ----
    t("mlp", mark("Feed-forward network (MLP)"), Mlp, mark("The block that transforms each position on its own: widen, apply a non-linearity, narrow."), mark("The MLP holds about two thirds of a transformer's parameters and is thought to store much of its factual knowledge as key-value-like memories."), "MLP(x) = W_down σ(W_up x)", &["swiglu", "activation_function", "neuron"]),
    t("swiglu", "SwiGLU", Gate, mark("A gated feed-forward block: one projection, passed through SiLU, multiplies another."), mark("SwiGLU uses three matrices (gate, up, down). The gate decides per hidden unit how much of the up-projection passes, and it trains better than a plain MLP of the same size."), "(SiLU(x W_g) ⊙ x W_u) W_d", &["mlp", "silu", "gate"]),
    t("gelu", "GELU", Activation, mark("A smooth activation that passes positive inputs and softly suppresses negative ones."), mark("GELU weights its input by the probability that a standard normal variable is below it. GPT-2, BERT and many vision models use it."), "GELU(x) = x Φ(x)", &["activation_function", "relu", "silu"]),
    t("relu", "ReLU", Activation, mark("The simplest activation: negative inputs become zero, positive ones pass unchanged."), mark("ReLU made deep networks practical because its gradient does not vanish for positive inputs. It is still the default in convolutional and small networks."), "ReLU(x) = max(0, x)", &["activation_function", "gelu"]),
    t("silu", "SiLU", Activation, mark("Sigmoid-weighted linear unit, also called swish: the input times its own sigmoid."), mark("SiLU is smooth and slightly negative for small negative inputs. It is the gate activation inside SwiGLU."), "SiLU(x) = x σ(x)", &["swiglu", "gelu", "activation_function"]),
    t("activation_function", mark("Activation function"), Activation, mark("The non-linear function applied after a linear layer."), mark("Without a non-linearity, a stack of linear layers collapses into a single linear map. The activation is what lets a network represent curved, complex functions."), "y = σ(Wx + b)", &["relu", "gelu", "silu", "neuron"]),
    t("neuron", mark("Neuron"), Mlp, mark("One hidden unit: a weighted sum of inputs followed by an activation."), mark("In a transformer's MLP each of the intermediate dimensions is a neuron. Some respond to recognisable concepts, but most take part in many features at once."), "a = σ(w · x + b)", &["mlp", "superposition", "feature"]),
    // ---- experts ----
    t("moe", mark("Mixture of experts"), Experts, mark("A layer with many feed-forward experts of which only a few run for each token."), mark("MoE grows the parameter count without growing the work per token: a router picks the top-k experts, and their outputs are mixed by the router's weights."), "y = Σ_{i∈topk} gᵢ Eᵢ(x)", &["expert", "router", "top_k_routing"]),
    t("expert", mark("Expert"), Experts, mark("One of the feed-forward networks inside a mixture-of-experts layer."), mark("Experts are ordinary MLPs. Despite the name they rarely specialise in topics people would recognise; they tend to split work by token type and syntax."), "", &["moe", "router"]),
    t("router", mark("Router"), Experts, mark("The small layer that scores the experts for each token and chooses which ones run."), mark("The router is a linear map from the hidden state to one score per expert, followed by softmax and a top-k selection."), "g = softmax(W_r x)", &["moe", "top_k_routing", "load_balancing"]),
    t("top_k_routing", mark("Top-k routing"), Experts, mark("Sending each token only to the k experts with the highest router scores."), mark("With k experts active out of N, compute per token is roughly k/N of a dense layer of the same total size."), "active = k / N", &["router", "moe"]),
    t("load_balancing", mark("Load balancing"), Experts, mark("A training pressure that keeps tokens spread evenly over the experts."), mark("Without it, a few experts win early and the rest go unused. An auxiliary loss or a per-expert bias evens out the routing."), "L_aux = N Σ fᵢ Pᵢ", &["router", "moe"]),
    // ---- output and sampling ----
    t("logit", mark("Logit"), Softmax, mark("A raw score for one possible next token, before it is turned into a probability."), mark("The output head produces one logit per vocabulary entry. Only differences between logits matter: adding a constant to all of them leaves the probabilities unchanged."), "z = h W_out", &["softmax", "lm_head", "temperature"]),
    t("softmax", mark("Softmax"), Softmax, mark("The function that turns a list of scores into probabilities that are positive and sum to 1."), mark("Softmax exponentiates each score and divides by the total, so larger scores win disproportionately. It is used for next-token probabilities and for attention weights."), "pᵢ = e^{zᵢ} / Σⱼ e^{zⱼ}", &["logit", "temperature", "attention"]),
    t("lm_head", mark("Output head"), Softmax, mark("The final matrix that turns the last hidden state into one logit per vocabulary token."), mark("Also called the unembedding or LM head. It has the same shape as the embedding table and is sometimes the very same matrix."), "z = Norm(h_L) W_U", &["logit", "tied_embeddings", "embedding_table"]),
    t("probability_distribution", mark("Probability distribution"), Softmax, mark("A set of probabilities over all possible next tokens."), mark("A language model is a machine that outputs this distribution. Generation is choosing from it again and again, feeding each choice back in."), "Σ p(t) = 1", &["softmax", "sampling", "entropy"]),
    t("greedy", mark("Greedy decoding"), Sampling, mark("Always choosing the single most likely next token."), mark("Greedy decoding is deterministic and good for short factual answers, but it tends to repeat itself in long text."), "t = argmax p", &["sampling", "temperature", "beam_search"]),
    t("sampling", mark("Sampling"), Sampling, mark("Choosing the next token at random according to its probability."), mark("Sampling gives varied, natural text. Temperature, top-k, top-p and min-p reshape or trim the distribution before the draw."), "t ~ p", &["temperature", "top_k", "top_p", "min_p"]),
    t("temperature", mark("Temperature"), Sampling, mark("A dial that sharpens (low) or flattens (high) the next-token distribution."), mark("Logits are divided by the temperature before softmax. Near 0 it approaches greedy decoding; above 1 unlikely tokens gain probability."), "pᵢ = softmax(zᵢ / T)", &["softmax", "sampling", "entropy"]),
    t("top_k", mark("Top-k sampling"), Sampling, mark("Sampling only from the k most likely tokens."), mark("Everything outside the k best is set to zero probability and the rest renormalised. A fixed k is crude: sometimes 2 options are sensible, sometimes 200."), "keep tokens with rank ≤ k", &["top_p", "min_p", "sampling"]),
    t("top_p", mark("Top-p (nucleus) sampling"), Sampling, mark("Sampling from the smallest set of tokens whose probabilities add up to p."), mark("The nucleus adapts to the model's confidence: few tokens when it is sure, many when it is not."), "smallest S with Σ_{i∈S} pᵢ ≥ p", &["top_k", "min_p", "sampling"]),
    t("min_p", mark("Min-p sampling"), Sampling, mark("Dropping every token whose probability is below a fraction of the top token's."), mark("Min-p scales the cut-off with the best candidate, which keeps creative options at high temperature without letting nonsense in."), "keep pᵢ ≥ min_p × p_max", &["top_p", "temperature"]),
    t("repetition_penalty", mark("Repetition penalty"), Sampling, mark("Lowering the scores of tokens that already appeared, to discourage loops."), mark("Logits of previously used tokens are divided (if positive) or multiplied (if negative) by the penalty. Too strong a penalty harms grammar, since common words must repeat."), "zᵢ ← zᵢ / r  (zᵢ > 0)", &["sampling", "logit"]),
    t("beam_search", mark("Beam search"), Sampling, mark("Keeping the few most likely partial outputs at every step instead of one."), mark("Beam search approximates the most probable whole sequence. It suits translation and speech recognition, where there is one right answer, more than open-ended writing."), "keep top-B of score(t₁…tₙ) = Σ log p", &["greedy", "sampling"]),
    // ---- metrics ----
    t("perplexity", mark("Perplexity"), Curve, mark("How surprised a model is by a text, on average: lower is better."), mark("Perplexity is the exponential of the average negative log-probability per token. A perplexity of 10 means the model was as unsure as if choosing uniformly among 10 tokens."), "PPL = exp(−(1/n) Σ log p(tᵢ | t<ᵢ))", &["cross_entropy", "entropy"]),
    t("entropy", mark("Entropy"), Curve, mark("How spread out a probability distribution is: zero when certain, high when unsure."), mark("Measured in bits or nats, entropy of the next-token distribution shows confidence at each step. Spikes often mark where the model is guessing."), "H = −Σ pᵢ log pᵢ", &["perplexity", "kl_divergence", "temperature"]),
    t("cross_entropy", mark("Cross-entropy loss"), Train, mark("The training loss: minus the log-probability the model gave to the correct next token."), mark("Language models are trained to minimise average cross-entropy over billions of tokens; its exponential is perplexity."), "L = −log p(t_true)", &["perplexity", "gradient_descent"]),
    t("kl_divergence", mark("KL divergence"), Curve, mark("How different one probability distribution is from another."), mark("KL(P‖Q) is the extra surprise of using Q when the truth is P. It is zero only when they match, is not symmetric, and is used to compare a model before and after a change."), "KL(P‖Q) = Σ pᵢ log(pᵢ / qᵢ)", &["entropy", "cross_entropy", "activation_patching"]),
    t("mmlu", "MMLU", Bench, mark("A benchmark of multiple-choice exam questions across 57 subjects."), mark("Massive Multitask Language Understanding tests knowledge and reasoning from school to professional level. Random guessing scores 25%."), "accuracy = correct / total", &["benchmark", "perplexity"]),
    t("benchmark", mark("Benchmark"), Bench, mark("A fixed set of tasks with known answers, used to compare models."), mark("Scores depend on prompt format and scoring rules, and popular benchmarks can leak into training data, so small differences are often noise."), "", &["mmlu", "perplexity"]),
    t("tokens_per_second", mark("Tokens per second"), Speed, mark("How fast a model produces text."), mark("During decoding, speed is usually limited by memory bandwidth: every new token reads all active weights once. Quantised weights are faster mainly because they are smaller."), "tok/s ≈ bandwidth / bytes of weights", &["decode", "prefill", "quantisation"]),
    t("prefill", mark("Prefill"), Speed, mark("Processing the whole prompt at once before the first new token is written."), mark("Prefill runs all prompt tokens in parallel, so it is limited by compute rather than memory and is many times faster per token than decoding."), "", &["decode", "kv_cache", "time_to_first_token"]),
    t("decode", mark("Decode"), Speed, mark("Writing new tokens one at a time, each depending on all before it."), mark("Each decode step runs the whole model for one token and appends to the KV cache. It is sequential by nature."), "", &["prefill", "tokens_per_second", "kv_cache"]),
    t("time_to_first_token", mark("Time to first token"), Speed, mark("The wait between sending a prompt and seeing the first word of the answer."), mark("It is dominated by prefill, so it grows with prompt length."), "", &["prefill", "tokens_per_second"]),
    // ---- numbers and files ----
    t("parameter", mark("Parameter"), File, mark("One learned number in a model."), mark("A model's size is counted in parameters: 1.5B means one and a half billion numbers, learned during training and fixed afterwards."), "", &["weight", "tensor"]),
    t("weight", mark("Weight"), File, mark("A learned number that scales a connection; usually used for the matrices of a model."), mark("Weights and biases together are the parameters. Inference reads them; training changes them."), "y = W x + b", &["parameter", "tensor", "matmul"]),
    t("tensor", mark("Tensor"), File, mark("A block of numbers with a shape, such as a vector, a matrix or a stack of matrices."), mark("Model files are collections of named tensors, each with a shape and a number format."), "shape = [d₁, d₂, …]", &["weight", "safetensors", "gguf"]),
    t("matmul", mark("Matrix multiplication"), Mlp, mark("The core operation of neural networks: each output is a weighted sum of inputs."), mark("Almost all of a transformer's compute is matrix multiplication; about 2 floating-point operations per parameter per token."), "yᵢ = Σⱼ Wᵢⱼ xⱼ", &["weight", "tokens_per_second"]),
    t("quantisation", mark("Quantisation"), Quant, mark("Storing weights with fewer bits, trading a little accuracy for size and speed."), mark("Weights are grouped into blocks; each block stores small integers and a scale, so 16-bit numbers become 4 to 8 bits. Good methods lose very little quality."), "w ≈ scale × q,  q ∈ {−8 … 7}", &["q4_k", "q8_0", "gguf", "bf16"]),
    t("q4_k", "Q4_K", Quant, mark("A 4-bit GGUF format with blocks of 32 weights grouped into super-blocks of 256."), mark("Each block has its own 6-bit scale and minimum, stored inside a super-block with shared scales. It averages about 4.5 bits per weight."), "w = d·sc·q − dmin·m", &["quantisation", "gguf", "q8_0"]),
    t("q8_0", "Q8_0", Quant, mark("An 8-bit GGUF format: blocks of 32 weights with one 16-bit scale."), mark("Q8_0 is close to lossless and about 8.5 bits per weight. It is often the reference against which smaller formats are measured."), "w = d × q,  q ∈ [−127, 127]", &["quantisation", "q4_k"]),
    t("gguf", "GGUF", File, mark("The single-file model format of llama.cpp, holding weights, tokenizer and settings."), mark("GGUF stores metadata as key-value pairs and tensors in many quantised formats, aligned so the file can be memory-mapped and used without copying."), "", &["quantisation", "safetensors", "q4_k"]),
    t("safetensors", "safetensors", File, mark("A simple, safe tensor file format: a JSON header followed by raw tensor data."), mark("Unlike older pickle files, safetensors cannot run code when opened. It is the standard format on Hugging Face and can be memory-mapped."), "", &["gguf", "tensor", "bf16"]),
    t("bf16", "bf16", Quant, mark("Brain float 16: a 16-bit number with the range of a 32-bit float but less precision."), mark("bf16 keeps float32's 8 exponent bits and cuts the fraction to 7 bits. It is the usual format for training and for releasing weights."), "1 sign + 8 exponent + 7 fraction bits", &["fp16", "quantisation"]),
    t("fp16", "fp16", Quant, mark("Half-precision float: 16 bits with more precision than bf16 but a much smaller range."), mark("fp16 has 5 exponent bits, so very large values overflow. It is common for inference on GPUs."), "1 sign + 5 exponent + 10 fraction bits", &["bf16", "quantisation"]),
    t("int8", "int8", Quant, mark("8-bit integers, from −128 to 127, used for quantised weights or activations."), mark("Integer arithmetic is cheap, and a per-block or per-channel scale maps the integers back to real values."), "x ≈ s × q", &["quantisation", "q8_0"]),
    // ---- interpretability ----
    t("logit_lens", mark("Logit lens"), Lens, mark("Reading an intermediate layer's hidden state through the output head to see its guess so far."), mark("Applying the final norm and unembedding to the residual stream after each layer shows how the prediction forms: often vague early, sharpening in the late layers."), "zₗ = Norm(hₗ) W_U", &["residual_stream", "lm_head"]),
    t("induction_head", mark("Induction head"), Attention, mark("An attention head that continues patterns: after seeing \"A B … A\", it predicts B."), mark("It attends to the token that followed an earlier copy of the current token. Induction heads appear suddenly during training and drive much of in-context learning."), "", &["attention_head", "attention_pattern"]),
    t("attention_sink", mark("Attention sink"), Attention, mark("A position, usually the first token, that absorbs attention a head does not need elsewhere."), mark("Because softmax weights must sum to 1, heads park unused attention on a fixed position. Removing the first token from the cache breaks such models, which is why streaming keeps it."), "", &["attention_pattern", "softmax", "kv_cache"]),
    t("activation_patching", mark("Activation patching"), Patch, mark("Copying an internal activation from one run into another to see what it causes."), mark("Run a clean and a corrupted prompt, swap in one component's activation, and measure how much the answer recovers. It locates where information is carried."), "effect = metric(patched) − metric(corrupt)", &["direct_logit_attribution", "steering_vector"]),
    t("steering_vector", mark("Steering vector"), Patch, mark("A direction added to the residual stream to push the model's behaviour."), mark("Often found as the difference between mean activations on two contrasting prompt sets; adding it with a scale shifts style or topic without retraining."), "h ← h + α v", &["residual_stream", "activation_patching"]),
    t("direct_logit_attribution", mark("Direct logit attribution"), Lens, mark("How much each component's output pushes the logit of a chosen token directly."), mark("Because the residual stream is a sum, the final logit splits into a sum of each layer's and head's contribution projected on that token's unembedding."), "DLA_c = Norm(out_c) · W_U[:, t]", &["logit_lens", "residual_stream"]),
    t("sparse_autoencoder", mark("Sparse autoencoder"), Sparse, mark("A network trained to rewrite activations as a few active features out of many."), mark("An SAE maps a hidden state to a much wider, mostly-zero code and back. Its features are often easier to interpret than single neurons."), "f = ReLU(W_e h + b),  ĥ = W_d f", &["feature", "superposition", "autoencoder"]),
    t("feature", mark("Feature"), Sparse, mark("A direction in activation space that stands for something the model detects."), mark("Features are the units of interpretability: a model may represent a concept such as \"French text\" as a direction rather than a single neuron."), "", &["sparse_autoencoder", "superposition"]),
    t("superposition", mark("Superposition"), Sparse, mark("Representing more features than there are dimensions, by overlapping them."), mark("When features are rarely active together, a model can pack many into fewer dimensions at the cost of small interference, which makes single neurons polysemantic."), "", &["feature", "neuron"]),
    t("probe", mark("Probe"), Lens, mark("A simple classifier trained on hidden states to test what information they contain."), mark("If a linear probe can read a property from a layer, the information is present there in a linearly accessible form, though the model may not use it."), "ŷ = σ(w · h)", &["logit_lens", "feature"]),
    // ---- speech and vision ----
    t("mel_spectrogram", mark("Mel spectrogram"), Spectrogram, mark("A picture of sound: energy in each pitch band over time, on a scale that matches hearing."), mark("Audio is cut into short overlapping frames, each transformed to frequencies, then pooled into mel bands spaced like the ear. Whisper reads 80 or 128 bands every 10 ms."), "mel(f) = 2595 log₁₀(1 + f/700)", &["encoder", "convolution"]),
    t("patch", mark("Patch"), Patches, mark("A small square of an image treated as one token."), mark("Vision transformers cut a picture into patches such as 14×14 or 16×16 pixels, flatten each, and project it to the hidden size."), "n = (H/p) × (W/p)", &["vit", "embedding"]),
    t("vit", "ViT", Patches, mark("Vision transformer: a transformer encoder applied to image patches."), mark("ViT showed that, with enough data, plain attention over patches matches convolutional networks. It underlies CLIP and the vision side of multimodal models."), "", &["patch", "clip", "encoder"]),
    t("clip", "CLIP", Patches, mark("A model trained to place matching images and captions close together in one embedding space."), mark("CLIP trains an image encoder and a text encoder with a contrastive loss over millions of pairs, so it can compare any picture with any text."), "L = contrastive(cos(img, txt))", &["vit", "cosine_similarity", "embedding"]),
    // ---- classic networks ----
    t("convolution", mark("Convolution"), Kernel, mark("Sliding a small filter over an input and computing a weighted sum at each position."), mark("A convolution reuses the same weights at every position, so it detects a pattern wherever it appears. Stacked convolutions find edges, then textures, then parts and objects."), "y[i,j] = Σ K[u,v] x[i+u, j+v]", &["kernel", "feature_map", "stride"]),
    t("kernel", mark("Kernel"), Kernel, mark("The small grid of weights a convolution slides over its input."), mark("A 3×3 kernel over C input channels has 9C weights per output channel. Learned first-layer kernels often look like edge and colour detectors."), "K ∈ ℝ^(C_out × C_in × k × k)", &["convolution", "channel"]),
    t("feature_map", mark("Feature map"), Kernel, mark("The output of one convolution channel: where in the input its pattern was found."), mark("Each output channel produces one feature map. Bright areas mark where the kernel's pattern matched strongly."), "", &["convolution", "channel", "pooling"]),
    t("stride", mark("Stride"), Kernel, mark("How many positions a kernel moves between applications."), mark("A stride of 2 halves the width and height of the output, a cheap way to shrink the map while widening what each unit sees."), "out = ⌊(n + 2p − k)/s⌋ + 1", &["convolution", "pooling"]),
    t("pooling", mark("Pooling"), Pool, mark("Shrinking a feature map by summarising small regions, usually by the maximum or the average."), mark("Max pooling keeps the strongest response in each window, making the network tolerant of small shifts. Global average pooling turns a map into one number per channel."), "y = max(x in window)", &["feature_map", "receptive_field"]),
    t("receptive_field", mark("Receptive field"), Pool, mark("The region of the input that can influence one unit deep in the network."), mark("Each convolution or pooling layer widens it, so deep units respond to large parts of the picture."), "r_l = r_{l−1} + (k − 1) × Π strides", &["convolution", "pooling"]),
    t("channel", mark("Channel"), Kernel, mark("One of the parallel planes of a feature map, such as red, green and blue in an image."), mark("Convolutional layers turn C_in channels into C_out channels; deeper layers usually have more channels at lower resolution."), "", &["feature_map", "kernel"]),
    t("batch_norm", mark("Batch normalisation"), Norm, mark("Normalising each channel with statistics gathered over a batch during training."), mark("At inference the stored mean and variance are used, so batch norm becomes a fixed scale and shift that can be folded into the preceding convolution."), "y = γ (x − μ_B)/√(σ_B² + ε) + β", &["layer_norm", "convolution"]),
    t("dense_layer", mark("Fully connected layer"), Mlp, mark("A layer in which every output is connected to every input."), mark("Also called a dense or linear layer. Multilayer perceptrons are stacks of them with activations in between."), "y = σ(W x + b)", &["mlp", "neuron", "weight"]),
    t("recurrence", mark("Recurrence"), Recurrent, mark("Processing a sequence step by step, carrying a state from one step to the next."), mark("A recurrent network applies the same weights at every step; the hidden state is its memory of everything seen so far."), "hₜ = f(W xₜ + U hₜ₋₁ + b)", &["hidden_state", "lstm", "gru"]),
    t("hidden_state", mark("Hidden state"), Recurrent, mark("The vector a recurrent network carries from step to step as its memory."), mark("Its size is fixed, so everything the network remembers about the past must fit in it."), "hₜ ∈ ℝʰ", &["recurrence", "cell_state"]),
    t("lstm", "LSTM", Gate, mark("Long short-term memory: a recurrent cell with gates that decide what to forget, store and output."), mark("A separate cell state runs through time with only additive changes, letting information and gradients survive over long sequences."), "cₜ = fₜ⊙cₜ₋₁ + iₜ⊙c̃ₜ,  hₜ = oₜ⊙tanh(cₜ)", &["gate", "cell_state", "gru"]),
    t("gru", "GRU", Gate, mark("Gated recurrent unit: a simpler gated cell with update and reset gates and no separate cell state."), mark("The update gate blends the old state with a candidate; the reset gate decides how much of the past the candidate may use. It often matches an LSTM with fewer weights."), "hₜ = (1−zₜ)⊙hₜ₋₁ + zₜ⊙h̃ₜ", &["lstm", "gate", "recurrence"]),
    t("gate", mark("Gate"), Gate, mark("A vector of values between 0 and 1 that multiplies a signal, letting part of it through."), mark("Gates are computed by a sigmoid from the input and state. They make information flow learnable: open to keep, closed to block."), "g = σ(W x + U h + b)", &["lstm", "gru", "swiglu"]),
    t("cell_state", mark("Cell state"), Gate, mark("The LSTM's long-term memory lane, changed only by gated additions and erasures."), mark("Because it is updated additively, the cell state can carry information across hundreds of steps."), "cₜ = fₜ⊙cₜ₋₁ + iₜ⊙c̃ₜ", &["lstm", "gate"]),
    t("bidirectional", mark("Bidirectional"), Recurrent, mark("Reading a sequence both forwards and backwards and combining both views."), mark("A bidirectional RNN runs two networks in opposite directions; each step then knows both its past and its future."), "hₜ = [h→ₜ ; h←ₜ]", &["recurrence", "lstm"]),
    // ---- generative and training ----
    t("autoencoder", mark("Autoencoder"), Bottleneck, mark("A network that compresses its input to a small code and rebuilds it."), mark("The encoder shrinks the input to a bottleneck; the decoder reconstructs it. Training to rebuild well forces the code to keep what matters."), "x̂ = Dec(Enc(x)),  L = ‖x − x̂‖²", &["bottleneck", "latent", "vae"]),
    t("bottleneck", mark("Bottleneck"), Bottleneck, mark("The narrowest layer of a network, through which all information must pass."), mark("A narrow bottleneck forces compression: the network must discard detail and keep structure."), "", &["autoencoder", "latent"]),
    t("latent", mark("Latent"), Bottleneck, mark("A compressed internal representation, not directly observed."), mark("Latent spaces are where generative models work: diffusion models for images usually denoise a small latent, not the pixels."), "z = Enc(x)", &["vae", "diffusion", "bottleneck"]),
    t("vae", "VAE", Bottleneck, mark("Variational autoencoder: an autoencoder whose code is a probability distribution."), mark("The encoder outputs a mean and variance; a code is sampled and decoded. A KL term keeps codes near a standard normal, so new samples can be generated."), "L = ‖x − x̂‖² + KL(q(z|x) ‖ N(0, I))", &["autoencoder", "latent", "kl_divergence"]),
    t("diffusion", mark("Diffusion model"), Diffusion, mark("A generative model that creates data by gradually removing noise."), mark("Training adds noise to real examples and teaches a network to predict that noise. Generation starts from pure noise and denoises step by step into a sample."), "x_{t−1} = f(x_t, ε_θ(x_t, t))", &["latent", "vae"]),
    t("noise_level", mark("Noise level"), Schedule, mark("How much noise a diffusion latent holds at a step, written sigma (σ)."), mark("Sampling starts at the schedule's largest σ and ends near zero."), "x_σ = x₀ + σ ε,  ε ~ N(0, I)", &["noise_schedule", "sampler", "diffusion"]),
    t("noise_schedule", mark("Noise schedule"), Schedule, mark("The noise level a diffusion model was trained with at every timestep."), mark("For Stable Diffusion σ grows from about 0.03 to about 15 over 1000 timesteps; a sampler visits only a few of them."), "σ_t = √((1 − ᾱ_t) / ᾱ_t)", &["noise_level", "sampler"]),
    t("epsilon_prediction", mark("Epsilon prediction"), Diffusion, mark("The network predicts the noise that was added to the latent."), mark("Stable Diffusion 1.x is trained this way; the clean estimate is the latent minus σ·ε."), "x̂₀ = x_σ − σ ε_θ(x_σ, σ)", &["v_prediction", "noise_level", "unet"]),
    t("v_prediction", mark("V-prediction"), Diffusion, mark("The network predicts a mix of noise and clean signal instead of the noise alone."), mark("It keeps the target well scaled at every noise level; SD 2.x 768 models use it."), "v = α_t ε − σ_t x₀", &["epsilon_prediction", "noise_schedule"]),
    t("cfg", mark("Classifier-free guidance"), Guidance, mark("Running the network with and without the prompt and pushing the result towards what the prompt adds."), mark("Larger scales follow the prompt more closely but lose variety and, at extremes, oversaturate colours."), "ε = ε_u + s (ε_c − ε_u)", &["diffusion", "sampler"]),
    t("sampler", mark("Sampler"), Diffusion, mark("The rule a diffusion pipeline uses to go from one noise level to the next."), mark("Deterministic samplers give the same picture for a seed; ancestral ones add fresh noise every step."), "x_{i+1} = step(x_i, ε_θ(x_i, σ_i), σ_i → σ_{i+1})", &["ddim", "euler", "dpm_solver", "lcm"]),
    t("ddim", "DDIM", Diffusion, mark("Denoising diffusion implicit models: a deterministic sampler that skips most timesteps."), mark("20–50 steps replace the 1000 of training."), "x_{t−1} = √ᾱ_{t−1} x̂₀ + √(1 − ᾱ_{t−1}) ε_θ", &["sampler", "noise_schedule"]),
    t("euler", mark("Euler sampler"), Diffusion, mark("Following the denoising direction with plain Euler steps in σ."), mark("One network call per step; Euler ancestral adds noise back after each step."), "x_{i+1} = x_i + (σ_{i+1} − σ_i) (x_i − x̂₀)/σ_i", &["sampler", "dpm_solver"]),
    t("dpm_solver", "DPM-Solver", Diffusion, mark("A higher-order solver for the diffusion equation that needs fewer steps."), mark("It reuses the previous step's prediction and gives good pictures in 15–25 steps."), "", &["sampler", "euler", "ddim"]),
    t("lcm", "LCM", Diffusion, mark("Latent consistency model: a model distilled to jump to the clean picture in a few steps."), mark("Good pictures in 2–8 steps."), "", &["sampler", "lora"]),
    t("unet", "UNet", UShape, mark("A network that shrinks its input in stages, then grows it back, with connections across."), mark("In a diffusion model it predicts the noise at every latent position."), "", &["skip_connection", "cross_attention", "epsilon_prediction"]),
    t("skip_connection", mark("Skip connection"), UShape, mark("A path that carries a layer's output past the layers in between, to a later one."), mark("They keep the fine detail the narrow middle cannot hold."), "h_up = f([h_up ; h_down])", &["unet", "residual_connection"]),
    t("inpainting", mark("Inpainting"), Diffusion, mark("Repainting only a masked part of a picture while the rest stays."), mark("At every step the area outside the mask is reset to the original picture, noised to the current level."), "x ← m ⊙ x + (1 − m) ⊙ noised(x_init, σ)", &["latent", "sampler"]),
    t("lora", "LoRA", LowRank, mark("Low-rank adaptation: fine-tuning by learning a small correction made of two thin matrices."), mark("Instead of changing a large weight W, LoRA learns B·A with rank r much smaller than d. Adapters are tiny, swappable files."), "W' = W + B A,  B ∈ ℝ^(d×r), A ∈ ℝ^(r×d)", &["fine_tuning", "weight"]),
    t("fine_tuning", mark("Fine-tuning"), Train, mark("Training an already trained model further on a smaller, specific dataset."), mark("Instruction tuning, chat tuning and domain adaptation are all fine-tuning. It changes behaviour much more than knowledge."), "", &["lora", "gradient_descent", "chat_template"]),
    t("gradient_descent", mark("Gradient descent"), Train, mark("Training by repeatedly nudging every weight a little in the direction that lowers the loss."), mark("The gradient points uphill on the loss surface; stepping against it, with a learning rate, slowly finds good weights. Adam is the usual variant."), "w ← w − η ∇L(w)", &["backpropagation", "cross_entropy"]),
    t("backpropagation", mark("Backpropagation"), Train, mark("Computing the gradient of the loss for every weight by applying the chain rule backwards."), mark("One backward pass costs about twice a forward pass and gives the gradient for all parameters at once."), "∂L/∂w = ∂L/∂y · ∂y/∂w", &["gradient_descent", "residual_connection"]),
];

pub fn get(id: &str) -> Option<&'static Term> {
    TERMS.iter().find(|t| t.id == id)
}

/// The key a term's name is translated under. "Patch" is also a button (to patch activations),
/// so the picture patch has its own key.
fn key(t: &Term) -> &'static str {
    if t.id == "patch" {
        mark("Image patch")
    } else {
        t.name
    }
}

pub fn name(t: &Term) -> String {
    tr_dyn(key(t))
}

/// Lower-case a text without changing the byte length of any character, so byte ranges found in
/// the lowered text are valid in the original.
fn lower(s: &str) -> String {
    s.chars()
        .map(|c| {
            let mut l = c.to_lowercase();
            match (l.next(), l.next()) {
                (Some(x), None) if x.len_utf8() == c.len_utf8() => x,
                _ => c,
            }
        })
        .collect()
}

/// The words to look for: (lowered pattern, term index), longest first. Built once per language.
fn patterns() -> Vec<(String, usize)> {
    static CACHE: OnceLock<RwLock<(String, Vec<(String, usize)>)>> = OnceLock::new();
    let code = crate::lang::code();
    let cache = CACHE.get_or_init(|| RwLock::new((String::new(), Vec::new())));
    if let Ok(c) = cache.read() {
        if c.0 == code {
            return c.1.clone();
        }
    }
    let mut out: Vec<(String, usize)> = Vec::new();
    for (i, t) in TERMS.iter().enumerate() {
        let mut add = |s: &str| {
            let s = lower(s.trim());
            if (s.chars().count() >= 2 || s.chars().next().is_some_and(|c| matches!(c as u32, 0x3400..=0x9FFF | 0xAC00..=0xD7AF))) && !out.iter().any(|(p, _)| *p == s) {
                out.push((s, i));
            }
        };
        let english = t.name;
        // "Feed-forward network (MLP)" is also found as "feed-forward network" and "MLP".
        let base = english.split(" (").next().unwrap_or(english);
        add(base);
        if let Some(inner) = english.split(" (").nth(1) {
            add(inner.trim_end_matches(')'));
        }
        if base.is_ascii() && !base.ends_with('s') && base.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
            add(&format!("{base}s"));
        }
        let own = tr_dyn(key(t));
        if own != english {
            // "피드포워드 네트워크(MLP)", "前馈网络（MLP）": the bracket may follow without a space.
            let own = own.replace('（', " (").replace('）', ")").replace(" (", "(").replace('(', " (");
            let b = own.split(" (").next().unwrap_or(&own).trim().to_string();
            add(&b);
            // Arabic names carry the article; inside a sentence the word often appears without it.
            if let Some(bare) = b.strip_prefix("ال").filter(|w| w.chars().count() >= 3) {
                add(bare);
            }
            // Languages that inflect: match the stems of the words, whatever ending follows
            // ("остаточному потоку" for "остаточный поток", "dikkatte" for "dikkat").
            for st in stems(&lower(b.trim()), code) {
                add(&st);
            }
            for form in crate::glossary_forms::extra(code, t.id, &lower(b.trim())) {
                add(&form);
            }
            if let Some(inner) = own.split(" (").nth(1) {
                add(inner.trim_end_matches(')'));
            }
        }
    }
    // Longest first; a stem pattern is as long as its stem, and loses a tie to a whole word, so
    // "decoder" is not taken by the stem of Dutch "decoderen".
    let plain_len = |p: &str| p.trim_start_matches('\u{1}').len();
    out.sort_by(|a, b| plain_len(&b.0).cmp(&plain_len(&a.0)).then(a.0.starts_with('\u{1}').cmp(&b.0.starts_with('\u{1}'))));
    if let Ok(mut c) = cache.write() {
        *c = (code.to_string(), out.clone());
    }
    out
}

/// Stem patterns ("\u{1}stem stem") for languages whose words change their endings, with the
/// stem alternations of each language (Ukrainian потік/потоку, увага/увазі; Polish uwaga/uwadze;
/// Turkish consonant softening dikkat/dikkati is covered by the stem, kat/kadı by a variant).
fn stems(term: &str, code: &str) -> Vec<String> {
    let cut = match code {
        "ru" | "uk" | "pl" | "be" | "bg" | "sr" | "cs" | "sk" => true,
        // Plural and gender endings (strato/strati, capa/capas, laag/lagen, lager/lagret).
        "it" | "es" | "pt" | "fr" | "nl" | "sv" | "de" => true,
        "tr" | "az" | "fi" | "hu" => false,
        _ => return Vec::new(),
    };
    // Every way each word may be written, then each combination as a pattern.
    let forms: Vec<Vec<String>> = term.split(' ').map(|w| word_forms(w, code)).collect();
    let mut combos: Vec<Vec<String>> = vec![Vec::new()];
    for f in &forms {
        combos = combos.into_iter().flat_map(|c| f.iter().map(move |w| [c.clone(), vec![w.clone()]].concat())).take(16).collect();
    }
    combos
        .into_iter()
        .filter_map(|words| {
            let cut_words: Vec<String> = words.iter().map(|w| stem_of(w, cut)).collect();
            cut_words.iter().all(|w| w.chars().count() >= 3).then(|| format!("\u{1}{}", cut_words.join(" ")))
        })
        .collect()
}

/// A word with its ending cut (2 letters from long words, 1 from middling ones).
fn stem_of(w: &str, cut: bool) -> String {
    let n = w.chars().count();
    let drop = if !cut || !w.chars().all(char::is_alphabetic) { 0 } else if n >= 7 { 2 } else if n >= 4 { 1 } else { 0 };
    w.chars().take(n - drop).collect()
}

/// The word and its alternants: the forms its stem takes in other cases.
fn word_forms(w: &str, code: &str) -> Vec<String> {
    let mut out = vec![w.to_string()];
    let chars: Vec<char> = w.chars().collect();
    let n = chars.len();
    if n < 3 || !chars.iter().all(|c| c.is_alphabetic()) {
        return out;
    }
    let vowel = |c: char| "аеєиіїоуюяыэёaeiouyąęó".contains(c);
    match code {
        "uk" => {
            // і in the last, closed syllable opens to о / е (потік → потоку, піч → печі).
            if !vowel(chars[n - 1]) {
                if let Some(k) = chars.iter().rposition(|&c| vowel(c)).filter(|&k| chars[k] == 'і') {
                    for v in ['о', 'е'] {
                        let mut c = chars.clone();
                        c[k] = v;
                        out.push(c.into_iter().collect());
                    }
                }
            }
            // г/к/х before the dative and locative ending -і turn into з/ц/с (увага → увазі).
            if vowel(chars[n - 1]) && n >= 4 {
                if let Some(alt) = match chars[n - 2] { 'г' => Some('з'), 'к' => Some('ц'), 'х' => Some('с'), _ => None } {
                    let mut c = chars[..n - 2].to_vec();
                    c.extend([alt, 'і']);
                    out.push(c.into_iter().collect());
                }
            }
        }
        "ru" => {
            // A fleeting о / е in the last syllable (сон → сна, ветер → ветра).
            if !vowel(chars[n - 1]) && n >= 4 && matches!(chars[n - 2], 'о' | 'е') {
                let mut c = chars.clone();
                c.remove(n - 2);
                out.push(c.into_iter().collect());
            }
        }
        "pl" => {
            // Stem consonants that soften before -e (uwaga → uwadze, ręka → ręce, siła → sile).
            if vowel(chars[n - 1]) && n >= 4 {
                let head: String = chars[..n - 2].iter().collect();
                let alt = match chars[n - 2] {
                    'g' => Some("dzie"),
                    'k' => Some("ce"),
                    'ł' => Some("le"),
                    'r' => Some("rze"),
                    't' => Some("cie"),
                    'd' => Some("dzie"),
                    _ => None,
                };
                if let Some(a) = alt {
                    out.push(format!("{head}{a}"));
                }
            }
        }
        "tr" => {
            // Final p/ç/t/k soften before a vowel ending (kitap → kitabı, ağaç → ağacı).
            if let Some(soft) = match chars[n - 1] { 'p' => Some('b'), 'ç' => Some('c'), 't' => Some('d'), 'k' => Some('ğ'), _ => None } {
                let mut c = chars.clone();
                c[n - 1] = soft;
                out.push(c.into_iter().collect());
            }
        }
        _ => {}
    }
    out
}

/// Scripts written without spaces between words, where a match is never widened to a word.
fn unspaced(c: char) -> bool {
    matches!(c as u32, 0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF | 0x3040..=0x30FF | 0x3400..=0x9FFF | 0xF900..=0xFAFF)
}

/// Widen a match to the whole word as written: prefixed clitics (Arabic و/ب/ال…, Hebrew ה/ו/ב…)
/// and endings (Russian, Turkish, German, Hindi…) are underlined with the word.
fn whole_word(low: &str, mut a: usize, mut b: usize) -> (usize, usize) {
    let part = |c: char| c.is_alphabetic() || matches!(c as u32, 0x0300..=0x036F | 0x064B..=0x065F | 0x0670 | 0x0900..=0x0DFF | 0x200C | 0x200D);
    if low[a..b].chars().next().is_some_and(unspaced) {
        return (a, b);
    }
    while let Some(c) = low[..a].chars().next_back().filter(|&c| part(c) && !unspaced(c)) {
        a -= c.len_utf8();
    }
    while let Some(c) = low[b..].chars().next().filter(|&c| part(c) && !unspaced(c)) {
        b += c.len_utf8();
    }
    (a, b)
}

/// Where a stem pattern matches at `a` (a word start): the end of the last word.
fn stem_match(low: &str, a: usize, stems: &[&str]) -> Option<usize> {
    let mut pos = a;
    for (k, st) in stems.iter().enumerate() {
        if !low[pos..].starts_with(st) {
            return None;
        }
        pos += st.len();
        while let Some(c) = low[pos..].chars().next().filter(|c| c.is_alphabetic()) {
            pos += c.len_utf8();
        }
        if k + 1 < stems.len() {
            if !low[pos..].starts_with(' ') {
                return None;
            }
            pos += 1;
        }
    }
    Some(pos)
}

/// Where glossary terms occur in `text`: (byte range, term id), in order, never overlapping.
pub fn find_terms(text: &str) -> Vec<(std::ops::Range<usize>, &'static str)> {
    find_in(text, &patterns())
}

/// `find_terms` against a given list of (lowered pattern, term index).
fn find_in(text: &str, patterns: &[(String, usize)]) -> Vec<(std::ops::Range<usize>, &'static str)> {
    let low = lower(text);
    let mut taken: Vec<(std::ops::Range<usize>, &'static str)> = Vec::new();
    let mut used_terms: Vec<usize> = Vec::new();
    for (p, i) in patterns {
        let (p, i) = (p.as_str(), *i);
        if used_terms.contains(&i) {
            continue;
        }
        let stemmed: Option<Vec<&str>> = p.strip_prefix('\u{1}').map(|s| s.split(' ').collect());
        let first = stemmed.as_ref().map_or(p, |s| s[0]);
        let mut from = 0;
        while let Some(at) = low[from..].find(first) {
            let a = from + at;
            let b = match &stemmed {
                None => a + p.len(),
                Some(st) => {
                    let starts_word = !low[..a].chars().next_back().is_some_and(char::is_alphanumeric);
                    match stem_match(&low, a, st).filter(|_| starts_word) {
                        Some(end) => end,
                        None => {
                            from = a + first.len();
                            continue;
                        }
                    }
                }
            };
            from = b;
            // Words written with Latin letters must stand alone ("token" not inside "tokenizer").
            let edge = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
            let first_ascii = p.chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
            let last_ascii = p.chars().next_back().is_some_and(|c| c.is_ascii_alphanumeric());
            // English names stand alone; a translated name may take endings (German "Gewichte").
            // (Languages that inflect or join words put endings on borrowed names too: Polish
            // "tokenów", Dutch "decoderlaag".)
            let english = lower(TERMS[i].name).contains(p.trim_end_matches('s')) && !matches!(crate::lang::code(), "pl" | "ru" | "uk" | "tr" | "it" | "es" | "pt" | "fr" | "nl" | "sv" | "de" | "ko");
            if (first_ascii && edge(low[..a].chars().next_back())) || (last_ascii && english && edge(low[b..].chars().next())) {
                continue;
            }
            let (a, b) = whole_word(&low, a, b);
            if taken.iter().any(|(r, _)| a < r.end && r.start < b) {
                continue;
            }
            taken.push((a..b, TERMS[i].id));
            used_terms.push(i);
            break;
        }
    }
    taken.sort_by_key(|(r, _)| r.start);
    taken
}

// ---- the card ----

pub const CARD_W: f32 = 380.0;

/// The floating explanation card for a term, placed under (or over) `anchor` and kept on screen.
/// Draw it last in a frame so it sits above everything.
pub fn term_card(ui: &mut Ui, anchor: Rect, term: &Term, t: f32) {
    let (sw, sh) = ui.canvas.size();
    let w = CARD_W.min(sw - 24.0);
    let inner = w - 32.0;
    let short = tr_dyn(term.short);
    let long = tr_dyn(term.long);
    let short_h = ui.paragraph_height(inner, &short, 13.0, Font::Medium);
    let long_h = ui.paragraph_height(inner, &long, 12.0, Font::Regular);
    let formula_h = if term.formula.is_empty() { 0.0 } else { 34.0 };
    // "See also" chips, wrapped onto more lines when the names are long.
    let label = tr("See also");
    let lw = ui.text_width(&label, 11.0, Font::Regular) + 8.0;
    let mut chips: Vec<(String, f32, f32, usize)> = Vec::new();
    let (mut dx, mut line) = (lw + 4.0, 0usize);
    for id in term.related {
        let Some(rt) = get(id) else { continue };
        let n = name(rt);
        let nw = (ui.text_width(&n, 11.0, Font::Medium) + 14.0).min(inner);
        if dx + nw > inner && dx > lw + 4.0 {
            line += 1;
            dx = 0.0;
        }
        chips.push((n, dx, nw, line));
        dx += nw + 6.0;
    }
    let related_h = if chips.is_empty() { 0.0 } else { 26.0 + 24.0 * line as f32 };
    let anim_h = 110.0;
    let h = 16.0 + 24.0 + 6.0 + short_h + 10.0 + anim_h + 12.0 + long_h + 8.0 + formula_h + related_h + 12.0;
    let mut x = anchor.x + anchor.w / 2.0 - w / 2.0;
    x = x.clamp(12.0, (sw - w - 12.0).max(12.0));
    let below = anchor.bottom() + 8.0;
    let y = if below + h <= sh - 12.0 { below } else { (anchor.y - 8.0 - h).max(12.0) };
    let r = Rect::new(x, y, w, h);
    ui.canvas.fill_round_rect(Rect::new(r.x + 2.0, r.y + 6.0, r.w, r.h), 12.0, Color::rgba(0, 0, 0, 0.35));
    ui.canvas.fill_round_rect(r, 12.0, c(PANEL));
    ui.canvas.stroke_round_rect(r, 12.0, 1.0, white(0.12));
    let mut yy = r.y + 16.0;
    let col = Rect::new(r.x + 16.0, 0.0, inner, 0.0);
    ui.label(ui.at(col, 0.0, inner, yy, 24.0), &name(term), 16.0, Font::Bold, c(INK));
    yy += 30.0;
    ui.paragraph(Rect::new(col.x, yy, inner, short_h), &short, 13.0, Font::Medium, c(INK));
    yy += short_h + 10.0;
    let stage = Rect::new(col.x, yy, inner, anim_h);
    ui.canvas.fill_round_rect(stage, 8.0, c(BG));
    animate(ui, stage.inset(8.0), term.anim, t);
    yy += anim_h + 12.0;
    ui.paragraph(Rect::new(col.x, yy, inner, long_h), &long, 12.0, Font::Regular, white(0.72));
    yy += long_h + 8.0;
    if !term.formula.is_empty() {
        let f = Rect::new(col.x, yy, inner, 26.0);
        ui.canvas.fill_round_rect(f, 6.0, white(0.05));
        // Formulas read left to right in every language.
        ui.text.draw_in(ui.canvas, term.formula, f.pad(10.0, 0.0, 10.0, 0.0), 12.0, Font::Mono, c(GOLD), 0.0);
        yy += formula_h;
    }
    if !chips.is_empty() {
        ui.label(ui.at(col, 0.0, lw, yy, 20.0), &label, 11.0, Font::Regular, c(MUTED));
        for (n, dx, nw, line) in &chips {
            let chip = ui.at(col, *dx, *nw, yy + 24.0 * *line as f32, 20.0);
            ui.canvas.fill_round_rect(chip, 10.0, c(TEAL).with_alpha(0.14));
            ui.label_center(chip, n, 11.0, Font::Medium, c(TEAL));
        }
    }
    ui.state.animating = true;
}

// ---- the animations ----

/// The looping picture for a family of terms, inside `r`, at time `t` seconds.
pub fn animate(ui: &mut Ui, r: Rect, anim: Anim, t: f32) {
    ui.canvas.push_clip(r);
    match anim {
        Tokens => tokens(ui, r, t),
        Embed => embed(ui, r, t),
        Softmax => softmax_bars(ui, r, t, 1.0),
        Attention => attention(ui, r, t),
        Heads => heads(ui, r, t),
        Cache => cache(ui, r, t),
        Residual => residual(ui, r, t),
        Norm => norm(ui, r, t),
        Rotary => rotary(ui, r, t),
        Mlp => mlp(ui, r, t),
        Activation => activation(ui, r, t),
        Experts => experts(ui, r, t),
        Sampling => sampling(ui, r, t),
        Curve => curve(ui, r, t),
        Quant => quant(ui, r, t),
        File => file(ui, r, t),
        Lens => lens(ui, r, t),
        Patch => patch(ui, r, t),
        Sparse => sparse(ui, r, t),
        Spectrogram => spectrogram(ui, r, t),
        Patches => patches(ui, r, t),
        Kernel => kernel(ui, r, t),
        Pool => pool(ui, r, t),
        Recurrent => recurrent(ui, r, t),
        Gate => gate(ui, r, t),
        Diffusion => diffusion(ui, r, t),
        Bottleneck => bottleneck(ui, r, t),
        LowRank => low_rank(ui, r, t),
        Window => window(ui, r, t),
        Speed => speed(ui, r, t),
        Bench => bench(ui, r, t),
        Train => train(ui, r, t),
        CrossAttention => cross(ui, r, t),
        Schedule => schedule(ui, r, t),
        Guidance => guidance(ui, r, t),
        UShape => ushape(ui, r, t),
    }
    ui.canvas.pop_clip();
}

fn accent(i: usize) -> Color {
    c([ORANGE, TEAL, BLUE, PINK, GOLD, PURPLE][i % 6])
}

/// Words split into token chips that slide apart and get ids.
fn tokens(ui: &mut Ui, r: Rect, t: f32) {
    let parts = ["The", " cat", " sat", " on", " the", " mat"];
    let k = looped(t, 5.0);
    let split = ease(Ease::InOutCubic, ((k - 0.15) / 0.3).clamp(0.0, 1.0)) * (1.0 - ease(Ease::InOutCubic, ((k - 0.85) / 0.15).clamp(0.0, 1.0)));
    let size = (r.h * 0.17).clamp(10.0, 18.0);
    let widths: Vec<f32> = parts.iter().map(|p| ui.text_width(p, size, Font::Mono)).collect();
    let gap = 10.0 * split;
    let total: f32 = widths.iter().sum::<f32>() + gap * (parts.len() - 1) as f32;
    let mut x = r.x + (r.w - total) / 2.0;
    let y = r.y + r.h * 0.42;
    for (i, p) in parts.iter().enumerate() {
        let w = widths[i];
        let chip = Rect::new(x - 3.0, y - size * 0.9, w + 6.0, size * 1.5);
        ui.canvas.fill_round_rect(chip, 4.0, accent(i).with_alpha(0.12 + 0.18 * split));
        ui.text.draw(ui.canvas, p, x, y + size * 0.25, size, Font::Mono, c(INK));
        let id = 400 + (hash01(i as u32, 7) * 9000.0) as u32;
        let s = id.to_string();
        let a = ((split - 0.6) / 0.4).clamp(0.0, 1.0);
        ui.text.draw_in(ui.canvas, &s, Rect::new(chip.x - 8.0, chip.bottom() + 4.0, chip.w + 16.0, 14.0), (size * 0.65).max(9.0), Font::Mono, accent(i).with_alpha(a), 0.5);
        x += w + gap;
    }
}

/// Points in a 2D map drifting to clusters, with one pair linked.
fn embed(ui: &mut Ui, r: Rect, t: f32) {
    let k = pulse(t, 6.0);
    let centers = [(0.25, 0.35), (0.7, 0.3), (0.5, 0.75)];
    for i in 0..36u32 {
        let g = (i % 3) as usize;
        let (cx, cy) = centers[g];
        let (rx, ry) = (hash01(i, 1), hash01(i, 2));
        let jx = (hash01(i, 3) - 0.5) * 0.22;
        let jy = (hash01(i, 4) - 0.5) * 0.22;
        let x = motion::lerp(rx, cx + jx, k) + 0.01 * wave(t, 3.0, hash01(i, 5));
        let y = motion::lerp(ry, cy + jy, k) + 0.01 * wave(t, 3.7, hash01(i, 6));
        ui.canvas.fill_circle(r.x + r.w * (0.06 + 0.88 * x), r.y + r.h * (0.06 + 0.88 * y), 3.0, accent(g).with_alpha(0.85));
    }
    let a = (r.x + r.w * 0.06, r.y + r.h * 0.94);
    for (g, (cx, cy)) in centers.iter().enumerate() {
        let b = (r.x + r.w * (0.06 + 0.88 * cx), r.y + r.h * (0.06 + 0.88 * cy));
        arrow(ui.canvas, a, (motion::lerp(a.0, b.0, 0.3 + 0.7 * k), motion::lerp(a.1, b.1, 0.3 + 0.7 * k)), 1.2, 6.0, accent(g).with_alpha(0.4 * k));
    }
}

/// Bars of logits that turn into probabilities.
pub fn softmax_bars(ui: &mut Ui, r: Rect, t: f32, temp: f32) {
    let logits = [2.6f32, 1.9, 1.2, 0.9, 0.3, -0.2, -0.8, -1.3];
    let k = ease(Ease::InOutCubic, (pulse(t, 5.0) * 1.4 - 0.2).clamp(0.0, 1.0));
    let m = logits.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = logits.iter().map(|z| ((z - m) / temp).exp()).collect();
    let s: f32 = e.iter().sum();
    let n = logits.len();
    let bw = r.w / n as f32;
    let base = r.y + r.h * 0.62;
    ui.canvas.fill_rect(Rect::new(r.x, base, r.w, 1.0), white(0.15));
    for i in 0..n {
        let z = logits[i] / 3.0;
        let p = e[i] / s;
        let x = r.x + i as f32 * bw + bw * 0.18;
        let w = bw * 0.64;
        let col = accent(i).mix(c(TEAL), k);
        // Logits stand above or below the line; probabilities all rise from the bottom.
        let (y0, h) = if k < 0.5 {
            let kk = 1.0 - k * 2.0;
            let h = z * r.h * 0.5 * kk;
            if h >= 0.0 { (base - h, h) } else { (base, -h) }
        } else {
            let kk = (k - 0.5) * 2.0;
            let h = p * r.h * 0.95 * kk;
            (base - h, h)
        };
        ui.canvas.fill_round_rect(Rect::new(x, y0, w, h.max(1.0)), 2.0, col.with_alpha(0.9));
    }
    let label = if k < 0.5 { "z" } else { "softmax(z)" };
    ui.text.draw_in(ui.canvas, label, Rect::new(r.x, r.bottom() - 16.0, r.w, 14.0), 10.0, Font::Mono, c(MUTED), 1.0);
}

/// A query dot sweeping across keys, the weights lighting up.
fn attention(ui: &mut Ui, r: Rect, t: f32) {
    let n = 7;
    let gap = r.w / n as f32;
    let ky = r.y + r.h * 0.3;
    let q = (t * 0.6).rem_euclid(n as f32) as usize;
    let qx = r.x + gap * (q as f32 + 0.5);
    let qy = r.bottom() - 14.0;
    for j in 0..n {
        let x = r.x + gap * (j as f32 + 0.5);
        let visible = j <= q;
        let wgt = if visible { (1.0 - (q as f32 - j as f32) / (q as f32 + 1.0)).powi(2) * (0.4 + 0.6 * hash01(q as u32, j as u32)) } else { 0.0 };
        let lit = wgt * pulse(t * 0.6 + 0.25, 1.0).max(0.3);
        if visible {
            ui.canvas.line(qx, qy - 6.0, x, ky + 8.0, 1.0 + 4.0 * lit, c(ORANGE).with_alpha(0.15 + 0.8 * lit));
        }
        ui.canvas.fill_round_rect(Rect::new(x - 9.0, ky - 8.0, 18.0, 16.0), 4.0, if visible { c(BLUE).with_alpha(0.25 + 0.7 * lit) } else { white(0.06) });
    }
    ui.canvas.fill_circle(qx, qy, 6.0, c(ORANGE));
    ui.canvas.stroke_circle(qx, qy, 6.0 + 4.0 * pulse(t, 1.0), 1.0, c(ORANGE).with_alpha(0.5));
}

/// A vector splitting into heads that work apart and merge again.
fn heads(ui: &mut Ui, r: Rect, t: f32) {
    let k = pulse(t, 4.0);
    let n = 4;
    let w = r.w * 0.8;
    let x0 = r.x + (r.w - w) / 2.0;
    let seg = w / n as f32;
    let cy = r.y + r.h / 2.0;
    for i in 0..n {
        let spread = (i as f32 - (n as f32 - 1.0) / 2.0) * 10.0 * k;
        let dy = (i as f32 - (n as f32 - 1.0) / 2.0) * r.h * 0.2 * k;
        let x = x0 + seg * i as f32 + spread;
        ui.canvas.fill_round_rect(Rect::new(x + 1.0, cy - 7.0 + dy, seg - 2.0, 14.0), 3.0, accent(i).with_alpha(0.85));
        if k > 0.3 {
            let a = (k - 0.3) / 0.7;
            for j in 0..5 {
                let px = x + 4.0 + j as f32 * (seg - 8.0) / 4.0;
                let h = 3.0 + 9.0 * hash01(i as u32, j as u32 + (t as u32 % 7)).max(0.1);
                ui.canvas.fill_rect(Rect::new(px - 1.0, cy + dy - 11.0 - h, 2.0, h), accent(i).with_alpha(0.6 * a));
            }
        }
    }
}

/// Columns of K and V filling up as tokens are written.
fn cache(ui: &mut Ui, r: Rect, t: f32) {
    let n = 12;
    let filled = (looped(t, 6.0) * (n as f32 + 2.0)) as usize;
    let cw = r.w / n as f32;
    for row in 0..2 {
        let y = r.y + r.h * (0.22 + 0.36 * row as f32);
        let col = if row == 0 { c(BLUE) } else { c(TEAL) };
        ui.text.draw(ui.canvas, if row == 0 { "K" } else { "V" }, r.x, y + 12.0, 11.0, Font::Mono, c(MUTED));
        for i in 0..n {
            let x = r.x + 16.0 + i as f32 * (cw - 1.4);
            let on = i < filled;
            let fresh = on && i + 1 == filled;
            ui.canvas.fill_round_rect(Rect::new(x, y, cw - 4.0, r.h * 0.26), 2.0, if fresh { c(ORANGE) } else if on { col.with_alpha(0.7) } else { white(0.05) });
        }
    }
}

/// The residual stream: a line running through blocks, growing as each adds to it.
fn residual(ui: &mut Ui, r: Rect, t: f32) {
    let n = 4;
    let y = r.y + r.h * 0.55;
    let path = Path::new(vec![(r.x + 6.0, y), (r.right() - 6.0, y)]);
    let k = looped(t, 4.0);
    for i in 0..n {
        let bx = r.x + r.w * (0.14 + 0.22 * i as f32);
        let b = Rect::new(bx, r.y + 6.0, r.w * 0.14, r.h * 0.28);
        let at = (bx + b.w / 2.0 - r.x) / r.w;
        let lit = (1.0 - ((k - at).abs() * 8.0)).clamp(0.0, 1.0);
        ui.canvas.fill_round_rect(b, 4.0, accent(i).with_alpha(0.25 + 0.6 * lit));
        ui.canvas.line(b.x + b.w * 0.3, y, b.x + b.w * 0.3, b.bottom(), 1.0, white(0.25));
        arrow(ui.canvas, (b.x + b.w * 0.7, b.bottom()), (b.x + b.w * 0.7, y - 2.0), 1.0, 5.0, white(0.25 + 0.5 * lit));
    }
    let grow = |x: f32| 1.5 + 5.0 * ((x - r.x) / r.w);
    for s in 0..40 {
        let a = s as f32 / 40.0;
        let x = r.x + 6.0 + a * (r.w - 12.0);
        ui.canvas.line(x, y, x + r.w / 40.0, y, grow(x), c(TEAL).with_alpha(0.5));
    }
    motion::particles(ui.canvas, &path, t, 6, 0.25, 2.5, c(INK));
}

/// A scattered vector squeezed to a common scale.
fn norm(ui: &mut Ui, r: Rect, t: f32) {
    let k = ease(Ease::InOutCubic, pulse(t, 4.0));
    let n = 16;
    let bw = r.w / n as f32;
    let mid = r.y + r.h / 2.0;
    let raw: Vec<f32> = (0..n).map(|i| (hash01(i as u32, 11) - 0.45) * 3.0).collect();
    let rms = (raw.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
    for (i, v) in raw.iter().enumerate() {
        let h = motion::lerp(*v, v / rms, k) * r.h * 0.18;
        let x = r.x + i as f32 * bw + bw * 0.2;
        let rect = if h >= 0.0 { Rect::new(x, mid - h, bw * 0.6, h) } else { Rect::new(x, mid, bw * 0.6, -h) };
        ui.canvas.fill_rect(rect, c(PURPLE).mix(c(TEAL), k).with_alpha(0.85));
    }
    ui.canvas.fill_rect(Rect::new(r.x, mid, r.w, 1.0), white(0.2));
    for s in [-1.0, 1.0] {
        ui.canvas.fill_rect(Rect::new(r.x, mid - s * r.h * 0.18, r.w, 1.0), c(GOLD).with_alpha(0.3 * k));
    }
}

/// Rotary arrows turning at different speeds.
fn rotary(ui: &mut Ui, r: Rect, t: f32) {
    let n = 4;
    let rad = (r.h * 0.36).min(r.w / (n as f32 * 2.6));
    for i in 0..n {
        let cx = r.x + r.w * (i as f32 + 0.5) / n as f32;
        let cy = r.y + r.h * 0.5;
        ui.canvas.stroke_circle(cx, cy, rad, 1.0, white(0.15));
        let speed = 1.6 / 2.4f32.powi(i as i32);
        let a = t * speed * 1.6;
        let tip = (cx + a.cos() * rad, cy - a.sin() * rad);
        arrow(ui.canvas, (cx, cy), tip, 2.0, 7.0, accent(i));
        let trail = (0..12).map(|s| {
            let b = a - s as f32 * 0.08;
            (cx + b.cos() * rad * 0.82, cy - b.sin() * rad * 0.82)
        });
        let pts: Vec<(f32, f32)> = trail.collect();
        ui.canvas.polyline(&pts, 1.5, accent(i).with_alpha(0.35));
    }
}

/// Columns of nodes: narrow, wide, narrow, with flowing edges.
fn mlp(ui: &mut Ui, r: Rect, t: f32) {
    let cols = [4usize, 9, 4];
    let pos = |ci: usize, j: usize| -> (f32, f32) {
        let n = cols[ci];
        (r.x + r.w * (0.15 + 0.35 * ci as f32), r.y + r.h * (j as f32 + 0.5) / n as f32)
    };
    let k = looped(t, 3.0);
    for ci in 0..2 {
        for a in 0..cols[ci] {
            for b in 0..cols[ci + 1] {
                let w = hash01((ci * 100 + a) as u32, b as u32);
                if w < 0.55 {
                    continue;
                }
                let (p, q) = (pos(ci, a), pos(ci + 1, b));
                let phase = (k * 2.0 - ci as f32).clamp(0.0, 1.0);
                ui.canvas.line(p.0, p.1, q.0, q.1, 1.0, c(BLUE).with_alpha(0.1 + 0.45 * w * (phase * std::f32::consts::PI).sin()));
            }
        }
    }
    for (ci, &n) in cols.iter().enumerate() {
        for j in 0..n {
            let (x, y) = pos(ci, j);
            let on = hash01(ci as u32 * 31 + j as u32, (t / 3.0) as u32);
            ui.canvas.fill_circle(x, y, 4.5, accent(ci).with_alpha(0.3 + 0.7 * on));
        }
    }
}

/// An activation curve traced by a moving point.
fn activation(ui: &mut Ui, r: Rect, t: f32) {
    let f = |x: f32| x / (1.0 + (-1.702 * x).exp());
    let (lo, hi) = (-4.0f32, 4.0f32);
    let to = |x: f32, y: f32| (r.x + (x - lo) / (hi - lo) * r.w, r.y + r.h * 0.8 - y / 4.5 * r.h * 0.75);
    let o = to(0.0, 0.0);
    ui.canvas.fill_rect(Rect::new(r.x, o.1, r.w, 1.0), white(0.15));
    ui.canvas.fill_rect(Rect::new(o.0, r.y, 1.0, r.h), white(0.15));
    let pts: Vec<(f32, f32)> = (0..=60).map(|i| { let x = lo + (hi - lo) * i as f32 / 60.0; to(x, f(x)) }).collect();
    ui.canvas.polyline(&pts, 2.0, c(TEAL));
    let relu: Vec<(f32, f32)> = (0..=2).map(|i| { let x = lo + (hi - lo) * i as f32 / 2.0; to(x, x.max(0.0)) }).collect();
    ui.canvas.polyline(&relu, 1.0, white(0.25));
    let x = lo + (hi - lo) * pulse(t, 4.0);
    let p = to(x, f(x));
    ui.canvas.fill_circle(p.0, p.1, 5.0, c(ORANGE));
    ui.canvas.line(p.0, o.1, p.0, p.1, 1.0, c(ORANGE).with_alpha(0.4));
}

/// A token, a router, and the chosen experts lighting up.
fn experts(ui: &mut Ui, r: Rect, t: f32) {
    let n = 8;
    let step = (t / 1.5) as u32;
    let chosen: Vec<usize> = {
        let mut v: Vec<(usize, f32)> = (0..n).map(|i| (i, hash01(step, i as u32))).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.into_iter().take(2).map(|x| x.0).collect()
    };
    let k = ease(Ease::OutCubic, looped(t, 1.5) * 2.0);
    let src = (r.x + 14.0, r.y + r.h / 2.0);
    let router = (r.x + r.w * 0.3, r.y + r.h / 2.0);
    ui.canvas.fill_circle(src.0, src.1, 6.0, c(ORANGE));
    arrow(ui.canvas, (src.0 + 8.0, src.1), (router.0 - 10.0, router.1), 1.5, 6.0, white(0.4));
    ui.canvas.fill_round_rect(Rect::new(router.0 - 8.0, router.1 - 16.0, 16.0, 32.0), 4.0, c(GOLD).with_alpha(0.85));
    for i in 0..n {
        let y = r.y + r.h * (i as f32 + 0.5) / n as f32;
        let x = r.x + r.w * 0.72;
        let on = chosen.contains(&i);
        if on {
            ui.canvas.line(router.0 + 8.0, router.1, motion::lerp(router.0 + 8.0, x - 10.0, k), motion::lerp(router.1, y, k), 2.0, c(TEAL).with_alpha(0.8));
        }
        ui.canvas.fill_round_rect(Rect::new(x - 10.0, y - r.h / n as f32 * 0.35, r.w * 0.2, r.h / n as f32 * 0.7), 3.0, if on { c(TEAL).with_alpha(0.3 + 0.6 * k) } else { white(0.07) });
    }
}

/// A distribution with a cut-off sweeping, then a draw.
fn sampling(ui: &mut Ui, r: Rect, t: f32) {
    let n = 10;
    let probs: Vec<f32> = (0..n).map(|i| (-(i as f32) * 0.45).exp()).collect();
    let s: f32 = probs.iter().sum();
    let bw = r.w / n as f32;
    let cut = 2 + ((pulse(t, 5.0) * 6.0) as usize);
    let pick = (hash01((t / 1.25) as u32, 3) * cut as f32) as usize;
    for i in 0..n {
        let h = probs[i] / s * r.h * 2.2;
        let keep = i < cut;
        let x = r.x + i as f32 * bw + bw * 0.15;
        let col = if i == pick { c(ORANGE) } else if keep { c(TEAL).with_alpha(0.75) } else { white(0.1) };
        ui.canvas.fill_round_rect(Rect::new(x, r.bottom() - h - 4.0, bw * 0.7, h), 2.0, col);
    }
    let cx = r.x + cut as f32 * bw;
    ui.canvas.line(cx, r.y, cx, r.bottom(), 1.0, c(GOLD).with_alpha(0.7));
}

/// A distribution flattening and sharpening, with its entropy.
fn curve(ui: &mut Ui, r: Rect, t: f32) {
    let width = 0.08 + 0.3 * pulse(t, 5.0);
    let g = |x: f32| (-(x - 0.4).powi(2) / (2.0 * width * width)).exp();
    let q = |x: f32| (-(x - 0.6).powi(2) / (2.0 * 0.12f32.powi(2))).exp();
    let pts: Vec<(f32, f32)> = (0..=60).map(|i| { let x = i as f32 / 60.0; (r.x + x * r.w, r.bottom() - 4.0 - g(x) * r.h * 0.85) }).collect();
    let qs: Vec<(f32, f32)> = (0..=60).map(|i| { let x = i as f32 / 60.0; (r.x + x * r.w, r.bottom() - 4.0 - q(x) * r.h * 0.6) }).collect();
    ui.canvas.fill_under(&pts, r.bottom() - 4.0, c(TEAL).with_alpha(0.25));
    ui.canvas.polyline(&pts, 2.0, c(TEAL));
    ui.canvas.polyline(&qs, 1.5, c(PINK).with_alpha(0.8));
    let h = (width / 0.38).clamp(0.0, 1.0);
    ui.canvas.fill_round_rect(Rect::new(r.right() - 14.0, r.bottom() - 4.0 - h * r.h * 0.8, 8.0, h * r.h * 0.8), 2.0, c(GOLD));
}

/// A smooth curve snapped onto a few levels.
fn quant(ui: &mut Ui, r: Rect, t: f32) {
    let levels = [16.0, 8.0, 4.0][((t / 3.0) as usize) % 3];
    let f = |x: f32| (x * 6.0).sin() * 0.6 + (x * 13.0).sin() * 0.25;
    let to = |x: f32, y: f32| (r.x + x * r.w, r.y + r.h / 2.0 - y * r.h * 0.42);
    let smooth: Vec<(f32, f32)> = (0..=80).map(|i| { let x = i as f32 / 80.0; to(x, f(x)) }).collect();
    ui.canvas.polyline(&smooth, 1.2, white(0.3));
    let n = 40;
    for i in 0..n {
        let x = (i as f32 + 0.5) / n as f32;
        let y = f(x);
        let qv = (y * levels / 2.0).round() / (levels / 2.0);
        let (px, py) = to(x, qv);
        ui.canvas.fill_rect(Rect::new(px - r.w / n as f32 / 2.0 + 0.5, py - 1.5, r.w / n as f32 - 1.0, 3.0), c(GOLD));
    }
    let bits = levels.log2() as u32;
    ui.text.draw_in(ui.canvas, &format!("{bits}-bit"), Rect::new(r.x, r.y, r.w, 14.0), 10.0, Font::Mono, c(GOLD), 1.0);
}

/// A file opening into named tensor blocks.
fn file(ui: &mut Ui, r: Rect, t: f32) {
    let k = ease(Ease::OutCubic, pulse(t, 5.0) * 1.3);
    let n = 7;
    for i in 0..n {
        let y = r.y + i as f32 * (r.h / n as f32) * k + 4.0;
        let w = r.w * (0.35 + 0.5 * hash01(i as u32, 9));
        ui.canvas.fill_round_rect(Rect::new(r.x + 8.0 + 20.0 * k, y, w * k.max(0.15), r.h / n as f32 - 4.0), 3.0, accent(i).with_alpha(0.25 + 0.5 * k));
    }
    ui.canvas.fill_round_rect(Rect::new(r.x, r.y, 10.0, r.h), 3.0, c(INK).with_alpha(0.7));
}

/// Layers as rows, a guess forming down the stack.
fn lens(ui: &mut Ui, r: Rect, t: f32) {
    let n = 8;
    let k = looped(t, 5.0) * (n as f32 + 2.0);
    let rh = r.h / n as f32;
    for i in 0..n {
        let y = r.y + i as f32 * rh;
        let on = (k - i as f32).clamp(0.0, 1.0);
        let conf = (i as f32 / (n - 1) as f32).powi(2);
        ui.canvas.fill_round_rect(Rect::new(r.x, y + 1.0, r.w * 0.18, rh - 2.0), 2.0, white(0.08));
        ui.canvas.fill_round_rect(Rect::new(r.x + r.w * 0.22, y + 2.0, r.w * 0.7 * (0.1 + 0.9 * conf) * on, rh - 4.0), 2.0, c(TEAL).mix(c(ORANGE), conf).with_alpha(0.8));
    }
}

/// Two runs side by side; one block copied across.
fn patch(ui: &mut Ui, r: Rect, t: f32) {
    let n = 5;
    let k = ease(Ease::InOutCubic, (looped(t, 4.0) * 2.0 - 0.4).clamp(0.0, 1.0));
    let lane = |row: usize| r.y + r.h * (0.25 + 0.5 * row as f32);
    for row in 0..2 {
        for i in 0..n {
            let x = r.x + r.w * (i as f32 + 0.5) / n as f32;
            ui.canvas.fill_round_rect(Rect::new(x - 12.0, lane(row) - 9.0, 24.0, 18.0), 4.0, if row == 0 { c(TEAL).with_alpha(0.6) } else { c(PINK).with_alpha(0.5) });
        }
    }
    let x = r.x + r.w * 2.5 / n as f32;
    let y = motion::lerp(lane(0), lane(1), k);
    ui.canvas.fill_round_rect(Rect::new(x - 12.0, y - 9.0, 24.0, 18.0), 4.0, c(TEAL));
    ui.canvas.stroke_round_rect(Rect::new(x - 14.0, y - 11.0, 28.0, 22.0), 5.0, 1.5, c(GOLD));
}

/// A dense vector expanding to a wide, mostly-empty code.
fn sparse(ui: &mut Ui, r: Rect, t: f32) {
    let n = 32;
    let bw = r.w / n as f32;
    let step = (t / 1.8) as u32;
    for i in 0..8 {
        let v = hash01(i, step + 50);
        ui.canvas.fill_rect(Rect::new(r.x + r.w * 0.3 + i as f32 * r.w * 0.05, r.y + 4.0, r.w * 0.04, r.h * 0.3 * v + 2.0), c(BLUE).with_alpha(0.8));
    }
    for i in 0..n {
        let on = hash01(i as u32, step) > 0.86;
        let h = if on { r.h * 0.4 * (0.5 + 0.5 * pulse(t, 1.8)) } else { 1.5 };
        ui.canvas.fill_rect(Rect::new(r.x + i as f32 * bw + 1.0, r.bottom() - h, bw - 2.0, h), if on { c(GOLD) } else { white(0.15) });
    }
}

/// A scrolling spectrogram.
fn spectrogram(ui: &mut Ui, r: Rect, t: f32) {
    let cols = 40;
    let rows = 16;
    let cw = r.w / cols as f32;
    let rh = r.h / rows as f32;
    let shift = (t * 8.0) as u32;
    for i in 0..cols {
        let ti = i as u32 + shift;
        for j in 0..rows {
            let formant = (-(j as f32 - 4.0 - 3.0 * ((ti as f32) * 0.21).sin()).powi(2) / 6.0).exp() + 0.6 * (-(j as f32 - 10.0 - 2.0 * ((ti as f32) * 0.13).cos()).powi(2) / 4.0).exp();
            let v = (formant * (0.5 + 0.5 * hash01(ti, j as u32))).clamp(0.0, 1.0);
            ui.canvas.fill_rect(Rect::new(r.x + i as f32 * cw, r.bottom() - (j + 1) as f32 * rh, cw + 0.5, rh + 0.5), c(PURPLE).mix(c(GOLD), v).with_alpha(0.1 + 0.85 * v));
        }
    }
}

/// A picture cut into patches that line up as tokens.
fn patches(ui: &mut Ui, r: Rect, t: f32) {
    let g = 4;
    let k = ease(Ease::InOutCubic, (pulse(t, 5.0) * 1.3 - 0.15).clamp(0.0, 1.0));
    let side = (r.h * 0.9).min(r.w * 0.4);
    let cell = side / g as f32;
    let (ox, oy) = (r.x + 4.0, r.y + (r.h - side) / 2.0);
    let line_y = r.y + r.h / 2.0 - cell * 0.35;
    for i in 0..g * g {
        let (gx, gy) = (i % g, i / g);
        let v = (((gx as f32 - 1.5).powi(2) + (gy as f32 - 1.5).powi(2)).sqrt() / 2.2).clamp(0.0, 1.0);
        let col = c(ORANGE).mix(c(BLUE), v);
        let from = (ox + gx as f32 * cell, oy + gy as f32 * cell);
        let size_to = (r.w - side - 20.0) / (g * g) as f32;
        let to = (ox + side + 14.0 + i as f32 * size_to, line_y);
        let x = motion::lerp(from.0, to.0, k);
        let y = motion::lerp(from.1, to.1, k);
        let s = motion::lerp(cell - 2.0, (size_to - 2.0).min(cell * 0.7), k);
        ui.canvas.fill_round_rect(Rect::new(x, y, s, s), 2.0, col.with_alpha(0.9));
    }
}

/// A kernel sliding over a grid, writing a feature map.
fn kernel(ui: &mut Ui, r: Rect, t: f32) {
    let g = 7;
    let cell = (r.h / g as f32).min(r.w * 0.45 / g as f32);
    let (ox, oy) = (r.x + 4.0, r.y + (r.h - cell * g as f32) / 2.0);
    let pos = (t * 3.0) as usize % ((g - 2) * (g - 2));
    let (kx, ky) = (pos % (g - 2), pos / (g - 2));
    for j in 0..g {
        for i in 0..g {
            let v = hash01(i as u32, j as u32);
            ui.canvas.fill_rect(Rect::new(ox + i as f32 * cell, oy + j as f32 * cell, cell - 1.0, cell - 1.0), white(0.05 + 0.25 * v));
        }
    }
    let kr = Rect::new(ox + kx as f32 * cell - 1.0, oy + ky as f32 * cell - 1.0, cell * 3.0 + 1.0, cell * 3.0 + 1.0);
    ui.canvas.fill_rect(kr, c(ORANGE).with_alpha(0.2));
    ui.canvas.stroke_round_rect(kr, 2.0, 1.5, c(ORANGE));
    let og = g - 2;
    let ocell = cell;
    let (px, py) = (r.right() - ocell * og as f32 - 4.0, oy + cell);
    for p in 0..og * og {
        let (i, j) = (p % og, p / og);
        let done = p <= pos;
        let v = hash01(i as u32 + 40, j as u32);
        ui.canvas.fill_rect(Rect::new(px + i as f32 * ocell, py + j as f32 * ocell, ocell - 1.0, ocell - 1.0), if done { c(TEAL).with_alpha(0.2 + 0.8 * v) } else { white(0.04) });
    }
    let cur = (px + kx as f32 * ocell + ocell / 2.0, py + ky as f32 * ocell + ocell / 2.0);
    ui.canvas.line(kr.right(), kr.y + kr.h / 2.0, cur.0, cur.1, 1.0, c(ORANGE).with_alpha(0.5));
}

/// 2×2 windows collapsing into their maximum.
fn pool(ui: &mut Ui, r: Rect, t: f32) {
    let g = 6;
    let k = ease(Ease::InOutCubic, pulse(t, 4.0));
    let cell = (r.h / g as f32).min(r.w * 0.45 / g as f32);
    let (ox, oy) = (r.x + r.w / 2.0 - cell * g as f32 / 2.0, r.y + (r.h - cell * g as f32) / 2.0);
    for bj in 0..g / 2 {
        for bi in 0..g / 2 {
            let vals: Vec<f32> = (0..4).map(|q| hash01((bi * 2 + q % 2) as u32, (bj * 2 + q / 2) as u32)).collect();
            let m = vals.iter().cloned().fold(0.0, f32::max);
            for q in 0..4 {
                let (i, j) = (bi * 2 + q % 2, bj * 2 + q / 2);
                let full = (ox + i as f32 * cell, oy + j as f32 * cell);
                let center = (ox + (bi as f32 * 2.0 + 0.5) * cell, oy + (bj as f32 * 2.0 + 0.5) * cell);
                let x = motion::lerp(full.0, center.0, k);
                let y = motion::lerp(full.1, center.1, k);
                let keep = vals[q] == m;
                let a = if keep { 1.0 } else { 1.0 - k };
                ui.canvas.fill_rect(Rect::new(x, y, cell - 1.0, cell - 1.0), c(TEAL).with_alpha((0.2 + 0.8 * vals[q]) * a));
            }
        }
    }
}

/// A cell unrolled in time, the state passing along.
fn recurrent(ui: &mut Ui, r: Rect, t: f32) {
    let n = 5;
    let k = looped(t, 4.0) * n as f32;
    let y = r.y + r.h * 0.5;
    for i in 0..n {
        let x = r.x + r.w * (i as f32 + 0.5) / n as f32;
        let on = (k - i as f32).clamp(0.0, 1.0);
        ui.canvas.fill_round_rect(Rect::new(x - 14.0, y - 12.0, 28.0, 24.0), 5.0, c(BLUE).with_alpha(0.2 + 0.7 * on));
        arrow(ui.canvas, (x, r.bottom() - 2.0), (x, y + 14.0), 1.2, 5.0, white(0.3 + 0.5 * on));
        if i + 1 < n {
            let nx = r.x + r.w * (i as f32 + 1.5) / n as f32;
            let lit = (k - i as f32 - 0.5).clamp(0.0, 1.0);
            arrow(ui.canvas, (x + 14.0, y), (nx - 15.0, y), 1.5 + 1.5 * lit, 6.0, c(ORANGE).with_alpha(0.25 + 0.75 * lit));
        }
    }
}

/// A gate opening and closing over a flowing signal.
fn gate(ui: &mut Ui, r: Rect, t: f32) {
    let open = ease(Ease::InOutCubic, pulse(t, 3.0));
    let y = r.y + r.h / 2.0;
    let gx = r.x + r.w / 2.0;
    let path_in = Path::new(vec![(r.x + 4.0, y), (gx - 6.0, y)]);
    motion::particles(ui.canvas, &path_in, t, 7, 0.6, 3.0, c(TEAL));
    let half = r.h * 0.42 * (1.0 - open);
    ui.canvas.fill_round_rect(Rect::new(gx - 4.0, r.y + 2.0, 8.0, half), 3.0, c(GOLD));
    ui.canvas.fill_round_rect(Rect::new(gx - 4.0, r.bottom() - 2.0 - half, 8.0, half), 3.0, c(GOLD));
    let path_out = Path::new(vec![(gx + 6.0, y), (r.right() - 4.0, y)]);
    for i in 0..7 {
        let kk = (t * 0.6 + i as f32 / 7.0).rem_euclid(1.0);
        let (x, yy) = path_out.at(kk);
        ui.canvas.fill_circle(x, yy, 3.0 * open.max(0.05), c(TEAL).with_alpha(open * (kk * std::f32::consts::PI).sin()));
    }
    ui.text.draw_in(ui.canvas, &format!("σ = {open:.2}"), Rect::new(r.x, r.y, r.w * 0.45, 14.0), 10.0, Font::Mono, c(GOLD), 0.0);
}

/// Noise resolving into a ring and dissolving again.
fn diffusion(ui: &mut Ui, r: Rect, t: f32) {
    let k = ease(Ease::InOutCubic, (pulse(t, 6.0) * 1.3 - 0.15).clamp(0.0, 1.0));
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    let rad = r.h * 0.34;
    for i in 0..140u32 {
        let a = hash01(i, 1) * std::f32::consts::TAU;
        let target = (cx + a.cos() * rad, cy + a.sin() * rad * 0.9);
        let noise = (r.x + hash01(i, 2) * r.w, r.y + hash01(i, 3) * r.h);
        let jitter = (1.0 - k) * 3.0;
        let x = motion::lerp(noise.0, target.0, k) + wave(t, 0.7, hash01(i, 4)) * jitter;
        let y = motion::lerp(noise.1, target.1, k) + wave(t, 0.9, hash01(i, 5)) * jitter;
        ui.canvas.fill_circle(x, y, 1.8, c(PURPLE).mix(c(GOLD), k));
    }
}

/// Wide, narrow, wide: an hourglass of layers.
fn bottleneck(ui: &mut Ui, r: Rect, t: f32) {
    let widths = [1.0, 0.65, 0.3, 0.12, 0.3, 0.65, 1.0];
    let n = widths.len();
    let k = looped(t, 4.0) * n as f32;
    for (i, w) in widths.iter().enumerate() {
        let x = r.x + r.w * (i as f32 + 0.5) / n as f32;
        let h = r.h * 0.9 * w;
        let on = (1.0 - (k - i as f32).abs()).clamp(0.0, 1.0);
        let col = if i == n / 2 { c(GOLD) } else if i < n / 2 { c(BLUE) } else { c(TEAL) };
        ui.canvas.fill_round_rect(Rect::new(x - 7.0, r.y + (r.h - h) / 2.0, 14.0, h), 3.0, col.with_alpha(0.3 + 0.7 * on));
    }
}

/// A big matrix plus the product of two thin ones.
fn low_rank(ui: &mut Ui, r: Rect, t: f32) {
    let k = ease(Ease::OutCubic, pulse(t, 4.0));
    let s = r.h * 0.85;
    let y = r.y + (r.h - s) / 2.0;
    let w0 = Rect::new(r.x, y, s, s);
    ui.canvas.fill_round_rect(w0, 3.0, c(BLUE).with_alpha(0.35));
    ui.text.draw_in(ui.canvas, "W", w0, 14.0, Font::Mono, c(INK), 0.5);
    ui.text.draw_in(ui.canvas, "+", Rect::new(w0.right(), y, 20.0, s), 14.0, Font::Mono, c(INK), 0.5);
    let b = Rect::new(w0.right() + 22.0, y, s * 0.16, s * k.max(0.1));
    ui.canvas.fill_round_rect(b, 2.0, c(ORANGE).with_alpha(0.85));
    let a = Rect::new(b.right() + 8.0, y, s * k.max(0.1), s * 0.16);
    ui.canvas.fill_round_rect(a, 2.0, c(TEAL).with_alpha(0.85));
    ui.text.draw_in(ui.canvas, "r", Rect::new(b.x, b.bottom() + 2.0, b.w, 12.0), 10.0, Font::Mono, c(MUTED), 0.5);
}

/// A window sliding along a row of tokens.
fn window(ui: &mut Ui, r: Rect, t: f32) {
    let n = 20;
    let w = 6;
    let cw = r.w / n as f32;
    let pos = ((t * 2.0) as usize) % (n - w + 1);
    let y = r.y + r.h / 2.0 - 8.0;
    for i in 0..n {
        let inside = i >= pos && i < pos + w;
        ui.canvas.fill_round_rect(Rect::new(r.x + i as f32 * cw + 1.0, y, cw - 2.0, 16.0), 2.0, if inside { c(TEAL).with_alpha(0.75) } else { white(0.08) });
    }
    ui.canvas.stroke_round_rect(Rect::new(r.x + pos as f32 * cw - 1.0, y - 4.0, w as f32 * cw + 2.0, 24.0), 4.0, 1.5, c(GOLD));
}

/// Tokens appearing one by one, faster after a burst.
fn speed(ui: &mut Ui, r: Rect, t: f32) {
    let k = looped(t, 5.0);
    let prompt = 10;
    let out = 10;
    let cw = r.w / (prompt + out) as f32;
    let y = r.y + r.h / 2.0 - 8.0;
    for i in 0..prompt + out {
        let shown = if i < prompt { k > 0.1 } else { k > 0.25 + (i - prompt) as f32 * 0.06 };
        let col = if i < prompt { c(BLUE) } else { c(ORANGE) };
        ui.canvas.fill_round_rect(Rect::new(r.x + i as f32 * cw + 1.0, y, cw - 2.0, 16.0), 2.0, if shown { col.with_alpha(0.8) } else { white(0.06) });
    }
}

/// Bars of scores rising, with a chance line.
fn bench(ui: &mut Ui, r: Rect, t: f32) {
    let k = ease(Ease::OutCubic, (looped(t, 5.0) * 2.0).min(1.0));
    let scores = [0.31, 0.48, 0.62, 0.74];
    let bw = r.w / scores.len() as f32;
    for (i, s) in scores.iter().enumerate() {
        let h = r.h * 0.9 * s * k;
        ui.canvas.fill_round_rect(Rect::new(r.x + i as f32 * bw + bw * 0.2, r.bottom() - h, bw * 0.6, h), 3.0, accent(i));
    }
    let chance = r.bottom() - r.h * 0.9 * 0.25;
    ui.canvas.line(r.x, chance, r.right(), chance, 1.0, white(0.35));
}

/// A ball rolling down a loss curve.
fn train(ui: &mut Ui, r: Rect, t: f32) {
    let f = |x: f32| 0.15 + 0.7 * (x - 0.62).powi(2) * 2.4 + 0.06 * (x * 18.0).sin();
    let to = |x: f32, y: f32| (r.x + x * r.w, r.bottom() - y * r.h * 0.9);
    let pts: Vec<(f32, f32)> = (0..=80).map(|i| { let x = i as f32 / 80.0; to(x, f(x).min(1.1)) }).collect();
    ui.canvas.polyline(&pts, 2.0, c(BLUE));
    let k = ease(Ease::OutCubic, looped(t, 4.0));
    let x = motion::lerp(0.05, 0.6, k);
    let p = to(x, f(x));
    ui.canvas.fill_circle(p.0, p.1 - 6.0, 6.0, c(ORANGE));
}

/// Two rows: decoder queries reaching up into encoder states.
fn cross(ui: &mut Ui, r: Rect, t: f32) {
    let n = 6;
    let enc_y = r.y + 12.0;
    let dec_y = r.bottom() - 12.0;
    let q = ((t * 0.8) as usize) % n;
    for i in 0..n {
        let x = r.x + r.w * (i as f32 + 0.5) / n as f32;
        ui.canvas.fill_round_rect(Rect::new(x - 12.0, enc_y - 8.0, 24.0, 16.0), 4.0, c(BLUE).with_alpha(0.7));
        ui.canvas.fill_round_rect(Rect::new(x - 12.0, dec_y - 8.0, 24.0, 16.0), 4.0, if i <= q { c(ORANGE).with_alpha(0.8) } else { white(0.07) });
    }
    let qx = r.x + r.w * (q as f32 + 0.5) / n as f32;
    for j in 0..n {
        let x = r.x + r.w * (j as f32 + 0.5) / n as f32;
        let w = hash01(q as u32, j as u32).powi(2);
        ui.canvas.line(qx, dec_y - 9.0, x, enc_y + 9.0, 0.8 + 3.0 * w, c(GOLD).with_alpha(0.15 + 0.7 * w * pulse(t * 0.8, 1.0).max(0.4)));
    }
}

/// σ over the timesteps (log scale) and a sampler's few steps sliding down it.
fn schedule(ui: &mut Ui, r: Rect, t: f32) {
    let n = 40;
    let y_of = |k: f32| r.bottom() - 6.0 - (r.h - 12.0) * (1.0 - (1.0 - k).powf(2.2));
    for i in 1..n {
        let (a, b) = ((i - 1) as f32 / (n - 1) as f32, i as f32 / (n - 1) as f32);
        ui.canvas.line(r.x + a * r.w, y_of(1.0 - a), r.x + b * r.w, y_of(1.0 - b), 1.5, c(TEAL));
    }
    let steps = 6;
    let on = (looped(t, 4.0) * steps as f32) as usize;
    for k in 0..steps {
        let a = 1.0 - k as f32 / (steps - 1) as f32;
        let x = r.x + (1.0 - a) * r.w;
        ui.canvas.fill_circle(x, y_of(a), if k == on { 5.0 } else { 3.0 }, if k <= on { c(ORANGE) } else { white(0.25) });
    }
    ui.text.draw_in(ui.canvas, "σ", Rect::new(r.x, r.y, 20.0, 14.0), 11.0, Font::Mono, c(GOLD), 0.0);
}

/// ε_uncond, ε_cond and the guided ε = ε_u + s(ε_c − ε_u) growing with the scale s.
fn guidance(ui: &mut Ui, r: Rect, t: f32) {
    let s = 1.0 + 6.5 * ease(Ease::InOutCubic, pulse(t, 5.0));
    let o = (r.x + r.w * 0.12, r.bottom() - 10.0);
    let u = (r.x + r.w * 0.32, r.y + r.h * 0.55);
    let cnd = (r.x + r.w * 0.42, r.y + r.h * 0.42);
    let g = (u.0 + (cnd.0 - u.0) * s * 0.35, u.1 + (cnd.1 - u.1) * s * 0.35);
    arrow(ui.canvas, (o.0, o.1), (u.0, u.1), 1.5, 6.0, c(BLUE));
    arrow(ui.canvas, (o.0, o.1), (cnd.0, cnd.1), 1.5, 6.0, c(TEAL));
    ui.canvas.line(u.0, u.1, g.0, g.1, 1.0, white(0.3));
    arrow(ui.canvas, (o.0, o.1), (g.0, g.1), 2.0, 7.0, c(ORANGE));
    ui.text.draw_in(ui.canvas, &format!("s = {s:.1}"), Rect::new(r.x, r.y, r.w * 0.5, 14.0), 10.0, Font::Mono, c(GOLD), 0.0);
}

/// Stages down and up a U, lit in turn, with the skip connections across.
fn ushape(ui: &mut Ui, r: Rect, t: f32) {
    let levels = 4;
    let on = (looped(t, 4.0) * (2 * levels + 1) as f32) as usize;
    let lh = r.h / (levels + 1) as f32;
    for l in 0..levels {
        let w = r.w * 0.2 * (1.0 - 0.15 * l as f32);
        let y = r.y + l as f32 * lh;
        let down = Rect::new(r.x + r.w * 0.05 + l as f32 * 8.0, y, w, lh - 4.0);
        let up = Rect::new(r.right() - r.w * 0.05 - w - l as f32 * 8.0, y, w, lh - 4.0);
        ui.canvas.fill_round_rect(down, 3.0, c(BLUE).with_alpha(if on == l { 0.9 } else { 0.35 }));
        ui.canvas.fill_round_rect(up, 3.0, c(TEAL).with_alpha(if on == 2 * levels - l { 0.9 } else { 0.35 }));
        ui.canvas.line(down.right(), y + lh / 2.0 - 2.0, up.x, y + lh / 2.0 - 2.0, 1.0, c(GOLD).with_alpha(0.5));
    }
    let mid = Rect::new(r.x + r.w * 0.4, r.y + levels as f32 * lh, r.w * 0.2, lh - 4.0);
    ui.canvas.fill_round_rect(mid, 3.0, c(GOLD).with_alpha(if on == levels { 0.9 } else { 0.35 }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enough_terms_with_unique_ids_and_valid_links() {
        assert!(TERMS.len() >= 120, "only {} terms", TERMS.len());
        let mut ids: Vec<&str> = TERMS.iter().map(|t| t.id).collect();
        ids.sort();
        let n = ids.len();
        ids.dedup();
        assert_eq!(n, ids.len(), "duplicate term ids");
        for t in TERMS {
            for r in t.related {
                assert!(get(r).is_some(), "{} links to unknown {}", t.id, r);
            }
        }
    }

    #[test]
    fn finds_words_but_not_inside_others() {
        let found = find_terms("Each token goes through attention; the tokenizer uses BPE.");
        let ids: Vec<&str> = found.iter().map(|f| f.1).collect();
        assert!(ids.contains(&"token") && ids.contains(&"attention") && ids.contains(&"tokenizer") && ids.contains(&"bpe"), "{ids:?}");
        let text = "Each token goes through attention; the tokenizer uses BPE.";
        for (r, id) in &found {
            if *id == "token" {
                assert_eq!(&text[r.clone()], "token");
            }
        }
    }

    /// Patterns for one term as `patterns()` builds them for language `code`.
    fn pats(code: &str, term: &str) -> Vec<(String, usize)> {
        let i = TERMS.iter().position(|t| t.id == "attention").unwrap_or(0);
        let mut v: Vec<(String, usize)> = std::iter::once(lower(term)).chain(stems(&lower(term), code)).map(|p| (p, i)).collect();
        v.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        v
    }

    fn found(code: &str, term: &str, text: &str) -> Vec<String> {
        find_in(text, &pats(code, term)).into_iter().map(|(r, _)| text[r].to_string()).collect()
    }

    #[test]
    fn inflected_words_are_underlined_whole() {
        assert_eq!(found("uk", "потік", "Дані йдуть по потоку далі."), ["потоку"]);
        assert_eq!(found("uk", "увага", "Завдяки увазі модель бачить усе."), ["увазі"]);
        assert_eq!(found("uk", "залишковий потік", "Він додає до залишкового потоку."), ["залишкового потоку"]);
        assert_eq!(found("ru", "внимание", "Слой с вниманием смотрит назад."), ["вниманием"]);
        assert_eq!(found("ru", "токен", "Каждый из токенов получает вектор."), ["токенов"]);
        assert_eq!(found("pl", "uwaga", "Dzięki uwadze model widzi kontekst."), ["uwadze"]);
        assert_eq!(found("tr", "dikkat", "Model dikkatle bakar."), ["dikkatle"]);
        assert_eq!(found("de", "Gewicht", "Die Gewichte werden gelernt."), ["Gewichte"]);
        assert_eq!(found("ar", "انتباه", "يعمل والانتباه معاً."), ["والانتباه"]);
        assert_eq!(found("he", "קשב", "המודל משתמש בקשב עצמי."), ["בקשב"]);
        assert_eq!(found("hi", "टोकन", "सभी टोकनों को देखा जाता है।"), ["टोकनों"]);
        // Scripts without spaces keep the exact match.
        assert_eq!(found("ja", "注意", "注意機構は"), ["注意"]);
    }
}
