"""Knowledge entries for the building blocks models are made from.

Each technique says what it is, how it shows up in a model's files, why it is
used, and links the paper that introduced it. The Architecture tab picks the
ones a model actually uses; ``scripts/check_links.py`` checks every link.
"""

from ..core.knowledge import Entry


def arxiv(title: str, identifier: str) -> tuple[str, str]:
    return (title, f"https://arxiv.org/abs/{identifier}")


ATTENTION = "Attention"
POSITION = "Position"
NORM = "Normalisation"
FEED_FORWARD = "Feed-forward"
EMBEDDING = "Embeddings and tokens"
STRUCTURE = "Structure"
COMPRESSION = "Compression and adapters"
GENERATION = "Image, audio and video"

ENTRIES = [
    # -- attention ---------------------------------------------------------------------
    Entry(
        id="technique.self_attention",
        group=ATTENTION,
        title="Multi-head self-attention",
        what="Each token builds its new representation by looking at every other token, weighting them by "
        "relevance. Several 'heads' do this in parallel, each learning a different kind of relation.",
        meaning="In the weights it is four matrices per layer: query, key and value projections, which "
        "decide what to look for and what to pass on, and an output projection that merges the heads.",
        why="It lets any token use information from any other in a single step, which is what replaced "
        "recurrent networks and made today's language, vision and audio models possible.",
        links=(arxiv("Attention Is All You Need (2017)", "1706.03762"),),
        related=("concept.attention", "technique.gqa", "technique.cross_attention"),
    ),
    Entry(
        id="technique.gqa",
        group=ATTENTION,
        title="Grouped-query attention",
        what="Attention in which several query heads share one key head and one value head, instead of each "
        "head having its own.",
        meaning="The key and value projection matrices are smaller than the query projection: with 9 "
        "query heads and 3 key/value heads they have a third of the rows.",
        why="It shrinks the cache a model keeps while generating, cutting memory use and speeding up "
        "inference, for almost no loss in quality.",
        links=(arxiv("GQA: Training Generalized Multi-Query Transformer Models (2023)", "2305.13245"),),
        related=("technique.self_attention", "technique.mqa"),
    ),
    Entry(
        id="technique.mqa",
        group=ATTENTION,
        title="Multi-query attention",
        what="The extreme form of sharing: every query head uses the same single key head and value head.",
        meaning="The key and value projections have the width of one head, however many query heads "
        "there are.",
        why="It gives the smallest possible generation cache, at some cost in quality. Grouped-query "
        "attention was introduced as the middle ground.",
        links=(arxiv("Fast Transformer Decoding: One Write-Head is All You Need (2019)", "1911.02150"),),
        related=("technique.gqa", "technique.self_attention"),
    ),
    Entry(
        id="technique.cross_attention",
        group=ATTENTION,
        title="Cross-attention",
        what="Attention where one sequence looks at a different one: a decoder reading an encoder's output, "
        "or an image generator reading the text prompt.",
        meaning="It appears as a second set of attention matrices in each layer, alongside self-attention.",
        why="It is how a model is conditioned on something: the text to translate, the audio to "
        "transcribe, or the prompt to draw.",
        links=(arxiv("Attention Is All You Need (2017)", "1706.03762"),),
        related=("technique.self_attention",),
    ),
    Entry(
        id="technique.sliding_window_attention",
        group=ATTENTION,
        title="Sliding-window attention",
        what="Attention restricted to a fixed window of nearby tokens rather than the whole sequence.",
        meaning="It is a setting, not a weight: the config gives the window size. Stacking layers still "
        "lets information travel further than one window.",
        why="Full attention costs grow with the square of the sequence length; a window makes long inputs "
        "affordable.",
        links=(arxiv("Longformer: The Long-Document Transformer (2020)", "2004.05150"),),
        related=("technique.self_attention",),
    ),
    # -- position ------------------------------------------------------------------------
    Entry(
        id="technique.rope",
        group=POSITION,
        title="Rotary position embeddings (RoPE)",
        what="A way of telling attention where tokens are by rotating the query and key vectors by an angle "
        "that depends on position.",
        meaning="It adds no weights at all: there is no position table in the file. It is visible only in "
        "the config, as a base frequency (rope_theta), and in the absence of position tensors.",
        why="It encodes relative distance directly in attention, generalises to longer sequences than "
        "learned tables, and has become the default in modern language models.",
        links=(arxiv("RoFormer: Enhanced Transformer with Rotary Position Embedding (2021)", "2104.09864"),),
        related=("technique.learned_positions", "technique.self_attention"),
    ),
    Entry(
        id="technique.learned_positions",
        group=POSITION,
        title="Learned position embeddings",
        what="A table with one learned vector per position, added to the token embeddings.",
        meaning="It is a tensor with one row per position, so its first dimension is the longest input "
        "the model can accept.",
        why="It is the simplest scheme and was used by the original GPT and BERT models. Its weakness is "
        "that the model cannot go beyond the positions it was trained with.",
        links=(arxiv("BERT: Pre-training of Deep Bidirectional Transformers (2018)", "1810.04805"),),
        related=("technique.rope", "technique.sinusoidal_positions"),
    ),
    Entry(
        id="technique.sinusoidal_positions",
        group=POSITION,
        title="Sinusoidal position encodings",
        what="Fixed position vectors made of sine and cosine waves of different frequencies.",
        meaning="They are computed, not learned, so they usually do not appear in the weights; when "
        "stored, the tensor shows smooth wave patterns in its heatmap.",
        why="The original transformer's scheme: no parameters, and defined for any position.",
        links=(arxiv("Attention Is All You Need (2017)", "1706.03762"),),
        related=("technique.learned_positions", "technique.rope"),
    ),
    Entry(
        id="technique.relative_position_bias",
        group=POSITION,
        title="Relative position bias",
        what="A small learned table of biases added to attention scores according to how far apart two "
        "tokens are.",
        meaning="It is a small tensor, with a few dozen distance buckets by the number of heads, often "
        "stored only in the first layer and shared by the rest.",
        why="It gives attention a notion of distance without position vectors, and is the scheme used by "
        "T5 and its relatives.",
        links=(
            arxiv("Self-Attention with Relative Position Representations (2018)", "1803.02155"),
            arxiv("Exploring the Limits of Transfer Learning with T5 (2019)", "1910.10683"),
        ),
        related=("technique.rope",),
    ),
    # -- normalisation -------------------------------------------------------------------
    Entry(
        id="technique.rmsnorm",
        group=NORM,
        title="RMSNorm",
        what="A normalisation layer that rescales a vector by its root-mean-square size, with a learned "
        "per-dimension gain and nothing else.",
        meaning="Each norm has a single weight vector and no bias. The weights sit near one, far from the "
        "zero-centred values of other tensors.",
        why="It is simpler and faster than LayerNorm and works as well, so most recent language models "
        "use it.",
        links=(arxiv("Root Mean Square Layer Normalization (2019)", "1910.07467"),),
        related=("technique.layernorm", "technique.pre_norm"),
    ),
    Entry(
        id="technique.layernorm",
        group=NORM,
        title="Layer normalisation",
        what="A layer that shifts and rescales each vector to zero mean and unit variance, then applies a "
        "learned gain and bias.",
        meaning="Each norm has two vectors: a weight near one and a bias near zero.",
        why="It keeps activations in a stable range through a deep stack, which is what makes "
        "transformers trainable.",
        links=(arxiv("Layer Normalization (2016)", "1607.06450"),),
        related=("technique.rmsnorm", "technique.pre_norm"),
    ),
    Entry(
        id="technique.batchnorm",
        group=NORM,
        title="Batch normalisation",
        what="A layer that normalises each channel using statistics gathered over training batches.",
        meaning="Besides a weight and bias it stores running_mean and running_var tensors, which are "
        "statistics, not learned weights, and often a num_batches_tracked counter.",
        why="It made deep convolutional networks trainable and is standard in CNNs such as ResNet.",
        links=(arxiv("Batch Normalization: Accelerating Deep Network Training (2015)", "1502.03167"),),
        related=("technique.layernorm", "technique.convolution"),
    ),
    Entry(
        id="technique.groupnorm",
        group=NORM,
        title="Group normalisation",
        what="A layer that normalises channels in small groups, independently for each input.",
        meaning="It has a weight and bias per channel and, unlike batch normalisation, stores no running "
        "statistics.",
        why="It behaves the same at any batch size, which suits diffusion models trained with small batches.",
        links=(arxiv("Group Normalization (2018)", "1803.08494"),),
        related=("technique.batchnorm", "technique.unet"),
    ),
    Entry(
        id="technique.pre_norm",
        group=NORM,
        title="Pre-normalisation",
        what="Placing the normalisation layer before attention and the feed-forward block, inside the "
        "residual branch, rather than after them.",
        meaning="It is a wiring choice, not a weight. A sign of it is one extra norm at the very end of "
        "the stack, needed because the residual stream itself is never normalised.",
        why="Gradients flow cleanly through the un-normalised residual path, so deep models train "
        "stably without careful warm-up.",
        links=(arxiv("On Layer Normalization in the Transformer Architecture (2020)", "2002.04745"),),
        related=("technique.rmsnorm", "technique.layernorm", "technique.residual"),
    ),
    # -- feed-forward --------------------------------------------------------------------
    Entry(
        id="technique.swiglu",
        group=FEED_FORWARD,
        title="SwiGLU feed-forward",
        what="A feed-forward block with three matrices instead of two: one branch is passed through the "
        "SiLU (Swish) function and multiplies the other, acting as a learned gate.",
        meaning="Each layer has gate, up and down projections. The config names the activation as silu.",
        why="At the same parameter count it gives better quality than a plain two-matrix block, and is "
        "used by Llama and most models descended from it.",
        links=(
            arxiv("GLU Variants Improve Transformer (2020)", "2002.05202"),
            arxiv("Searching for Activation Functions (2017)", "1710.05941"),
        ),
        related=("technique.gelu",),
    ),
    Entry(
        id="technique.gelu",
        group=FEED_FORWARD,
        title="GELU activation",
        what="A smooth activation function that scales each value by the probability that a normal "
        "variable falls below it.",
        meaning="It is a setting in the config (gelu, gelu_new or gelu_pytorch_tanh) with no weights of "
        "its own. The feed-forward block around it has two matrices.",
        why="It trains better than ReLU in transformers and was the standard choice from BERT and GPT-2 "
        "until gated blocks took over.",
        links=(arxiv("Gaussian Error Linear Units (2016)", "1606.08415"),),
        related=("technique.swiglu",),
    ),
    Entry(
        id="technique.moe",
        group=FEED_FORWARD,
        title="Mixture of experts",
        what="Several feed-forward blocks ('experts') per layer, with a small router that sends each token "
        "to only a few of them.",
        meaning="Each layer holds many copies of the feed-forward matrices plus a gate. Most of the "
        "model's parameters are in the experts, but only a fraction run for any token.",
        why="It adds capacity without adding proportional compute: the model is large on disk but runs "
        "like a smaller one.",
        links=(
            arxiv(
                "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (2017)",
                "1701.06538",
            ),
            arxiv("Mixtral of Experts (2024)", "2401.04088"),
        ),
        related=("technique.swiglu",),
    ),
    # -- embeddings and tokens -----------------------------------------------------------
    Entry(
        id="technique.tied_embeddings",
        group=EMBEDDING,
        title="Tied input and output embeddings",
        what="Using one matrix both to turn tokens into vectors at the input and to turn vectors back into "
        "token scores at the output.",
        meaning="The file contains an embedding table but no separate output matrix of the same shape.",
        why="It removes one of the largest tensors in the model and tends to improve quality, especially "
        "in small models where the embedding table is a big share of the parameters.",
        links=(arxiv("Using the Output Embedding to Improve Language Models (2016)", "1608.05859"),),
        related=("concept.module_breakdown",),
    ),
    Entry(
        id="technique.subword_tokenizer",
        group=EMBEDDING,
        title="Subword tokenisation",
        what="Splitting text into pieces smaller than words, chosen so that common words are one token and "
        "rare ones are built from several.",
        meaning="The tokenizer file names the algorithm: BPE (byte-pair encoding), WordPiece or Unigram. "
        "The size of its vocabulary is the first dimension of the embedding table.",
        why="A fixed vocabulary can then represent any text, including words never seen in training.",
        links=(
            arxiv("Neural Machine Translation of Rare Words with Subword Units (2015)", "1508.07909"),
            arxiv("SentencePiece: A simple and language independent subword tokenizer (2018)", "1808.06226"),
        ),
        related=("concept.tokens",),
    ),
    Entry(
        id="technique.patch_embedding",
        group=EMBEDDING,
        title="Patch embedding",
        what="Cutting an image into a grid of small squares and turning each one into a vector, so a "
        "transformer can treat the image as a sequence.",
        meaning="It is a convolution whose kernel size equals its stride (16 by 16 is typical), usually "
        "the only convolution in the model.",
        why="It is the step that let the transformer, designed for text, be applied to images.",
        links=(arxiv("An Image is Worth 16x16 Words (2020)", "2010.11929"),),
        related=("technique.convolution", "technique.self_attention"),
    ),
    # -- structure -----------------------------------------------------------------------
    Entry(
        id="technique.residual",
        group=STRUCTURE,
        title="Residual connections",
        what="Adding each block's output to its input, so every layer makes an adjustment to a running "
        "representation rather than replacing it.",
        meaning="It has no weights. It is the reason all layers of a transformer share one width: they "
        "all read from and write to the same stream.",
        why="It is what allows networks to be tens or hundreds of layers deep without the training "
        "signal fading.",
        links=(arxiv("Deep Residual Learning for Image Recognition (2015)", "1512.03385"),),
        related=("technique.pre_norm",),
    ),
    Entry(
        id="technique.convolution",
        group=STRUCTURE,
        title="Convolution",
        what="A small filter slid across an image, audio signal or feature map, detecting the same pattern "
        "wherever it occurs.",
        meaning="Convolution weights have three or more dimensions: output channels, input channels, then "
        "the kernel size. Their heatmaps show the kernel grid.",
        why="Sharing one filter across all positions makes vision and audio models efficient and gives "
        "them a built-in sense of locality.",
        links=(
            ("CS231n: Convolutional Neural Networks", "https://cs231n.github.io/convolutional-networks/"),
        ),
        related=("technique.batchnorm", "technique.patch_embedding"),
    ),
    # -- compression and adapters ----------------------------------------------------------
    Entry(
        id="technique.lora",
        group=COMPRESSION,
        title="LoRA adapters",
        what="A fine-tuning method that leaves the original weights frozen and learns a small low-rank "
        "update for each adapted matrix.",
        meaning="The file holds pairs of thin matrices, named lora_A and lora_B (or down and up), whose "
        "shared inner dimension is the rank. The file is tiny compared with the base model.",
        why="It makes fine-tuning cheap enough for one GPU and lets many adaptations of one base model be "
        "stored and swapped as small files.",
        links=(arxiv("LoRA: Low-Rank Adaptation of Large Language Models (2021)", "2106.09685"),),
        related=("metric.rank_90", "feature.compare"),
    ),
    Entry(
        id="technique.gguf_quantization",
        group=COMPRESSION,
        title="GGUF quantisation",
        what="llama.cpp's family of compression schemes, which store weights in blocks that share a scale "
        "so that each weight needs only a few bits.",
        meaning="The scheme is the tensor's data type: Q4_K is about 4.5 bits per weight, Q8_0 about 8.5. "
        "Files usually mix schemes, keeping sensitive tensors at higher precision. An 'imatrix' entry in "
        "the metadata means the rounding was tuned on sample text.",
        why="It is what lets large language models run on ordinary CPUs and laptops.",
        links=(("GGUF quantisation types", "https://huggingface.co/docs/hub/gguf#quantization-types"),),
        related=("concept.quantization", "format.gguf", "metric.bits_per_weight"),
    ),
    Entry(
        id="technique.mlx_quantization",
        group=COMPRESSION,
        title="MLX quantisation",
        what="MLX's compression scheme: each weight becomes a small integer, with one scale and one offset "
        "shared by every group of 64 weights.",
        meaning="A quantised layer is stored as three tensors (weight, scales, biases). ModelDive shows "
        "the weight decoded, with a type such as MLX_Q4.",
        why="It is how models are made small enough to run natively on Apple silicon.",
        links=(("MLX documentation", "https://ml-explore.github.io/mlx/"),),
        related=("format.mlx", "concept.quantization"),
    ),
    Entry(
        id="technique.bitsandbytes",
        group=COMPRESSION,
        title="bitsandbytes quantisation",
        what="4-bit or 8-bit quantisation applied by the bitsandbytes library when a model is loaded or "
        "saved with transformers.",
        meaning="The config has a quantization_config block naming the scheme (NF4 is the usual 4-bit one).",
        why="It lets large models be loaded, and fine-tuned with LoRA, on a single consumer GPU.",
        links=(arxiv("QLoRA: Efficient Finetuning of Quantized LLMs (2023)", "2305.14314"),),
        related=("technique.lora", "concept.quantization"),
    ),
    Entry(
        id="technique.integer_quantization",
        group=COMPRESSION,
        title="Integer quantisation",
        what="Storing weights as 8-bit integers with a scale and zero point, as produced by ONNX Runtime "
        "and similar tools.",
        meaning="Most of the model's parameters are int8 or uint8 tensors, with small float tensors "
        "beside them holding the scales.",
        why="It cuts a model to a quarter of its float32 size and speeds it up on CPUs.",
        links=(
            (
                "ONNX Runtime quantisation",
                "https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html",
            ),
        ),
        related=("concept.quantization", "format.onnx"),
    ),
    # -- image, audio and video ------------------------------------------------------------
    Entry(
        id="technique.latent_diffusion",
        group=GENERATION,
        title="Latent diffusion",
        what="Generating an image by starting from noise and removing it step by step, working in a small "
        "compressed 'latent' space instead of on pixels.",
        meaning="The model is a pipeline of separate networks: a denoiser (UNet or transformer), a VAE "
        "that converts between latents and pixels, and one or more text encoders.",
        why="Working in latent space made high-resolution image generation cheap enough to run on "
        "consumer hardware. It is the design behind Stable Diffusion.",
        links=(
            arxiv("High-Resolution Image Synthesis with Latent Diffusion Models (2021)", "2112.10752"),
            arxiv("Denoising Diffusion Probabilistic Models (2020)", "2006.11239"),
        ),
        related=("technique.unet", "technique.vae", "technique.cross_attention"),
    ),
    Entry(
        id="technique.unet",
        group=GENERATION,
        title="U-Net",
        what="A convolutional network that shrinks its input through a series of down blocks, expands it "
        "back through up blocks, and links matching levels with skip connections.",
        meaning="Tensor names follow the shape: down_blocks, mid_block and up_blocks, with resnets and "
        "attention layers inside each.",
        why="The skip connections preserve fine detail, which is why it became the standard denoiser in "
        "diffusion models.",
        links=(
            arxiv("U-Net: Convolutional Networks for Biomedical Image Segmentation (2015)", "1505.04597"),
        ),
        related=("technique.latent_diffusion", "technique.groupnorm", "technique.convolution"),
    ),
    Entry(
        id="technique.vae",
        group=GENERATION,
        title="Variational autoencoder",
        what="A pair of networks: an encoder that compresses an image into a small latent grid and a "
        "decoder that reconstructs the image from it.",
        meaning="It is the pipeline component named vae, with encoder and decoder halves.",
        why="It defines the compressed space a latent diffusion model works in, and has a large effect on "
        "fine detail such as faces and text.",
        links=(arxiv("Auto-Encoding Variational Bayes (2013)", "1312.6114"),),
        related=("technique.latent_diffusion",),
    ),
    Entry(
        id="technique.diffusion_transformer",
        group=GENERATION,
        title="Diffusion transformer",
        what="A diffusion model whose denoiser is a transformer working on patches of the latent image, "
        "instead of a U-Net.",
        meaning="The denoiser has transformer blocks and a patch embedding, with no down and up blocks.",
        why="It scales better with model size than a U-Net and is the basis of the newest image and video "
        "generators.",
        links=(arxiv("Scalable Diffusion Models with Transformers (2022)", "2212.09748"),),
        related=("technique.latent_diffusion", "technique.patch_embedding"),
    ),
    Entry(
        id="technique.audio_frontend",
        group=GENERATION,
        title="Audio front end",
        what="The layers that turn sound into a sequence a transformer can read: either convolutions over "
        "the raw waveform, or a spectrogram followed by a couple of convolutions.",
        meaning="They are the first tensors in the model, three-dimensional convolution weights named "
        "conv or feature_extractor.",
        why="Audio arrives at thousands of samples per second; this stage reduces it to tens of frames per "
        "second while keeping what matters for speech.",
        links=(
            arxiv("wav2vec 2.0: Self-Supervised Learning of Speech Representations (2020)", "2006.11477"),
            arxiv("Robust Speech Recognition via Large-Scale Weak Supervision (2022)", "2212.04356"),
        ),
        related=("technique.convolution",),
    ),
]
