"""Knowledge entries for model families: what each one is, how it is built, and its papers."""

from ..core.knowledge import Entry
from .techniques import arxiv


def docs(slug: str) -> tuple[str, str]:
    return ("Hugging Face documentation", f"https://huggingface.co/docs/transformers/model_doc/{slug}")


_TRANSFORMER = arxiv("Attention Is All You Need (2017)", "1706.03762")

ENTRIES = [
    Entry(
        id="architecture.llama",
        title="Llama",
        what="Meta's family of open language models, and the design most open models now copy. A file "
        "marked 'llama' is often not a Meta model at all, but another model built to the same blueprint.",
        meaning="A decoder-only transformer: a token embedding, then a stack of identical blocks, each "
        "with self-attention followed by a gated feed-forward block, then a final norm and an output "
        "layer. It normalises before each sub-block with RMSNorm, encodes position with RoPE inside "
        "attention, and from Llama 2 onwards shares key/value heads between query heads.",
        why="Its combination of choices became the standard recipe, so understanding it explains most "
        "open language models released since 2023.",
        links=(
            arxiv("LLaMA: Open and Efficient Foundation Language Models (2023)", "2302.13971"),
            arxiv("Llama 2: Open Foundation and Fine-Tuned Chat Models (2023)", "2307.09288"),
            arxiv("The Llama 3 Herd of Models (2024)", "2407.21783"),
            docs("llama"),
        ),
        related=(
            "technique.rope",
            "technique.rmsnorm",
            "technique.swiglu",
            "technique.gqa",
            "technique.pre_norm",
        ),
    ),
    Entry(
        id="architecture.mistral",
        title="Mistral",
        what="Mistral AI's language models, starting with Mistral 7B.",
        meaning="Built to the Llama blueprint (RoPE, RMSNorm, gated feed-forward, grouped-query attention) "
        "with the addition of sliding-window attention in the original release.",
        why="Mistral 7B showed that a carefully built 7-billion-parameter model could outperform much "
        "larger ones, and became one of the most fine-tuned bases.",
        links=(arxiv("Mistral 7B (2023)", "2310.06825"), docs("mistral")),
        related=("architecture.llama", "technique.sliding_window_attention", "technique.gqa"),
    ),
    Entry(
        id="architecture.mixtral",
        title="Mixtral",
        what="Mistral AI's mixture-of-experts language models.",
        meaning="A Mistral-style transformer in which each layer's feed-forward block is replaced by eight "
        "experts and a router that picks two of them for each token.",
        why="It has the knowledge capacity of a large model at the running cost of a much smaller one.",
        links=(arxiv("Mixtral of Experts (2024)", "2401.04088"), docs("mixtral")),
        related=("architecture.mistral", "technique.moe"),
    ),
    Entry(
        id="architecture.gemma",
        title="Gemma",
        what="Google's family of open language models, built from the same research as Gemini.",
        meaning="A decoder-only transformer along Llama lines (RoPE, RMSNorm, gated feed-forward) with a "
        "very large vocabulary, so the embedding table is an unusually big share of small Gemma models. "
        "Gemma 2 alternates local sliding-window attention with global attention.",
        why="It is the main open model line from Google and a common base for fine-tuning.",
        links=(
            arxiv("Gemma: Open Models Based on Gemini Research and Technology (2024)", "2403.08295"),
            arxiv("Gemma 2: Improving Open Language Models at a Practical Size (2024)", "2408.00118"),
            docs("gemma"),
        ),
        related=("architecture.llama", "technique.rope", "technique.rmsnorm"),
    ),
    Entry(
        id="architecture.qwen2",
        title="Qwen",
        what="Alibaba's family of open language models.",
        meaning="A decoder-only transformer on the Llama blueprint: RoPE, RMSNorm, gated feed-forward and "
        "grouped-query attention. Unlike Llama, its attention projections have biases.",
        why="A widely used multilingual family with strong small models.",
        links=(arxiv("Qwen2 Technical Report (2024)", "2407.10671"), docs("qwen2")),
        related=("architecture.llama", "technique.gqa"),
    ),
    Entry(
        id="architecture.phi3",
        title="Phi",
        what="Microsoft's family of small language models designed to run on phones and laptops.",
        meaning="A compact decoder-only transformer on the Llama blueprint. Its distinguishing feature "
        "is the training data, heavily filtered and synthetic, more than the architecture.",
        why="It showed how capable a model of a few billion parameters can be with the right data.",
        links=(arxiv("Phi-3 Technical Report (2024)", "2404.14219"), docs("phi3")),
        related=("architecture.llama",),
    ),
    Entry(
        id="architecture.gpt2",
        title="GPT-2",
        what="OpenAI's 2019 language model, and the reference design for decoder-only transformers.",
        meaning="A stack of blocks with self-attention and a two-matrix GELU feed-forward block, "
        "LayerNorm before each sub-block, a learned position table (wpe) added to the token embeddings "
        "(wte), and an output layer tied to the input embeddings. Its linear layers are stored "
        "transposed compared with most later models.",
        why="Small, open and thoroughly studied, it is the model most interpretability research is done "
        "on, and the starting point every later design is compared with.",
        links=(
            (
                "Language Models are Unsupervised Multitask Learners (2019)",
                "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf",
            ),
            _TRANSFORMER,
            docs("gpt2"),
        ),
        related=(
            "technique.learned_positions",
            "technique.gelu",
            "technique.layernorm",
            "technique.tied_embeddings",
        ),
    ),
    Entry(
        id="architecture.bert",
        title="BERT",
        what="Google's 2018 encoder model, which reads text in both directions to produce a representation "
        "of each token rather than to generate text.",
        meaning="An encoder-only transformer: token, position and segment embeddings summed together, "
        "then blocks of self-attention and a GELU feed-forward block, with LayerNorm applied after each "
        "sub-block (post-norm). Task heads sit on top.",
        why="It defined the pre-train-then-fine-tune approach and is still the basis of most embedding, "
        "search and classification models.",
        links=(
            arxiv("BERT: Pre-training of Deep Bidirectional Transformers (2018)", "1810.04805"),
            docs("bert"),
        ),
        related=("technique.learned_positions", "technique.layernorm", "technique.gelu"),
    ),
    Entry(
        id="architecture.roberta",
        title="RoBERTa",
        what="A re-trained BERT from Facebook AI with the same architecture and a better training recipe.",
        meaning="Architecturally identical to BERT. The differences are in training: more data, longer, "
        "larger batches, no next-sentence task, and a byte-level BPE tokenizer.",
        why="It showed that BERT had been significantly under-trained, and replaced it as the default "
        "encoder.",
        links=(
            arxiv("RoBERTa: A Robustly Optimized BERT Pretraining Approach (2019)", "1907.11692"),
            docs("roberta"),
        ),
        related=("architecture.bert",),
    ),
    Entry(
        id="architecture.distilbert",
        title="DistilBERT",
        what="A smaller, faster BERT made by training a compact model to imitate the full one.",
        meaning="BERT with half the layers and no segment embeddings; the block design is unchanged.",
        why="It keeps most of BERT's accuracy at 60% of the size, and popularised knowledge distillation "
        "for language models.",
        links=(arxiv("DistilBERT, a distilled version of BERT (2019)", "1910.01108"), docs("distilbert")),
        related=("architecture.bert",),
    ),
    Entry(
        id="architecture.deberta",
        title="DeBERTa",
        what="Microsoft's improved BERT-style encoder.",
        meaning="An encoder in which content and position are kept as separate vectors and attention is "
        "computed between them in both directions ('disentangled attention'), using relative positions.",
        why="It is among the strongest encoders for classification and understanding tasks.",
        links=(
            arxiv("DeBERTa: Decoding-enhanced BERT with Disentangled Attention (2020)", "2006.03654"),
            docs("deberta-v2"),
        ),
        related=("architecture.bert", "technique.relative_position_bias"),
    ),
    Entry(
        id="architecture.modernbert",
        title="ModernBERT",
        what="A 2024 redesign of the BERT encoder using what has been learned from language models since.",
        meaning="An encoder with RoPE instead of a position table, pre-normalisation, gated feed-forward "
        "blocks, and alternating local and global attention for long inputs.",
        why="It brings encoders up to date: faster, with much longer inputs, than BERT-era models.",
        links=(
            arxiv("Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (2024)", "2412.13663"),
            docs("modernbert"),
        ),
        related=("architecture.bert", "technique.rope"),
    ),
    Entry(
        id="architecture.t5",
        title="T5",
        what="Google's encoder-decoder model that treats every task as turning one piece of text into "
        "another.",
        meaning="A full transformer with both halves: an encoder that reads the input and a decoder that "
        "writes the output while attending to the encoder through cross-attention. Position is encoded "
        "by a relative position bias, and one embedding table is shared by encoder, decoder and output.",
        why="It is the standard encoder-decoder design, and its encoder is widely reused as the text "
        "encoder in image generators.",
        links=(arxiv("Exploring the Limits of Transfer Learning with T5 (2019)", "1910.10683"), docs("t5")),
        related=("technique.cross_attention", "technique.relative_position_bias"),
    ),
    Entry(
        id="architecture.bart",
        title="BART",
        what="Facebook AI's encoder-decoder model, trained to reconstruct text that has been corrupted.",
        meaning="A BERT-like encoder joined to a GPT-like decoder by cross-attention, with learned "
        "position tables and post-normalisation.",
        why="A standard base for summarisation and translation.",
        links=(arxiv("BART: Denoising Sequence-to-Sequence Pre-training (2019)", "1910.13461"), docs("bart")),
        related=("architecture.t5", "technique.cross_attention"),
    ),
    Entry(
        id="architecture.vit",
        title="Vision Transformer (ViT)",
        what="A transformer applied to images by cutting them into patches and treating the patches as "
        "a sequence.",
        meaning="A patch embedding (one convolution), a learned position table and a class token, then a "
        "standard encoder stack with LayerNorm before each sub-block and GELU feed-forward blocks.",
        why="It showed that transformers could match convolutional networks on images, and is the image "
        "encoder inside most multimodal models.",
        links=(arxiv("An Image is Worth 16x16 Words (2020)", "2010.11929"), docs("vit")),
        related=("technique.patch_embedding", "technique.learned_positions"),
    ),
    Entry(
        id="architecture.dinov2",
        title="DINOv2",
        what="Meta's self-supervised vision transformer, trained without labels.",
        meaning="A ViT with small additions (layer scale, optional register tokens). What is distinctive "
        "is the training method, not the architecture.",
        why="Its features work well for many vision tasks without fine-tuning, so it is a common frozen "
        "image backbone.",
        links=(
            arxiv("DINOv2: Learning Robust Visual Features without Supervision (2023)", "2304.07193"),
            docs("dinov2"),
        ),
        related=("architecture.vit",),
    ),
    Entry(
        id="architecture.clip",
        title="CLIP",
        what="OpenAI's model that learns images and text together, placing matching pairs close in one "
        "shared space.",
        meaning="Two separate encoders, a vision transformer and a text transformer, each ending in a "
        "projection into the shared space, plus a single learned temperature (logit_scale).",
        why="It connects language and vision: it is the text encoder in Stable Diffusion and the image "
        "encoder in many vision-language models.",
        links=(
            arxiv(
                "Learning Transferable Visual Models From Natural Language Supervision (2021)", "2103.00020"
            ),
            docs("clip"),
        ),
        related=("architecture.vit", "technique.patch_embedding"),
    ),
    Entry(
        id="architecture.siglip",
        title="SigLIP",
        what="Google's successor to CLIP, trained with a simpler pairwise loss.",
        meaning="The same two-encoder layout as CLIP. The change is the training loss (sigmoid instead of "
        "softmax), which adds a learned bias alongside the temperature.",
        why="It trains better at smaller batch sizes and is the image encoder in PaliGemma and many "
        "recent vision-language models.",
        links=(arxiv("Sigmoid Loss for Language Image Pre-Training (2023)", "2303.15343"), docs("siglip")),
        related=("architecture.clip",),
    ),
    Entry(
        id="architecture.llava",
        title="LLaVA",
        what="A vision-language model made by connecting an image encoder to a language model.",
        meaning="Three parts: a frozen CLIP vision tower, a small projector that maps image features into "
        "the language model's embedding space, and a language model that reads them as if they were "
        "tokens.",
        why="It showed that a simple projector is enough to make a language model see, and set the "
        "pattern most open vision-language models follow.",
        links=(arxiv("Visual Instruction Tuning (2023)", "2304.08485"), docs("llava")),
        related=("architecture.clip", "architecture.llama"),
    ),
    Entry(
        id="architecture.whisper",
        title="Whisper",
        what="OpenAI's speech recognition and translation model.",
        meaning="An encoder-decoder transformer. Audio is turned into a log-mel spectrogram, passed "
        "through two convolutions, and encoded; the decoder writes text while attending to the audio "
        "through cross-attention. It uses sinusoidal positions in the encoder and learned ones in the "
        "decoder.",
        why="Trained on 680,000 hours of audio, it is robust to accents and noise and is the default open "
        "speech-to-text model.",
        links=(
            arxiv("Robust Speech Recognition via Large-Scale Weak Supervision (2022)", "2212.04356"),
            docs("whisper"),
        ),
        related=("technique.audio_frontend", "technique.cross_attention"),
    ),
    Entry(
        id="architecture.wav2vec2",
        title="wav2vec 2.0",
        what="Facebook AI's speech model that learns from raw, unlabelled audio.",
        meaning="A stack of convolutions reads the raw waveform and feeds a transformer encoder. Position "
        "comes from a convolution rather than a table.",
        why="It made accurate speech recognition possible with very little labelled data.",
        links=(
            arxiv("wav2vec 2.0: Self-Supervised Learning of Speech Representations (2020)", "2006.11477"),
            docs("wav2vec2"),
        ),
        related=("technique.audio_frontend",),
    ),
    Entry(
        id="architecture.resnet",
        title="ResNet",
        what="The convolutional network that introduced residual connections.",
        meaning="A stem convolution, then four stages of residual blocks (layer1 to layer4), each made of "
        "convolutions with batch normalisation, ending in a pooled linear classifier.",
        why="It made very deep networks trainable. Its residual connection is in every transformer.",
        links=(arxiv("Deep Residual Learning for Image Recognition (2015)", "1512.03385"), docs("resnet")),
        related=("technique.residual", "technique.batchnorm", "technique.convolution"),
    ),
    Entry(
        id="architecture.convnext",
        title="ConvNeXt",
        what="A convolutional network redesigned using ideas from vision transformers.",
        meaning="Stages of blocks built from a large depthwise convolution, LayerNorm and a GELU "
        "feed-forward block, in place of ResNet's batch-normalised convolutions.",
        why="It showed that convolutional networks, modernised, remain competitive with transformers.",
        links=(arxiv("A ConvNet for the 2020s (2022)", "2201.03545"), docs("convnext")),
        related=("architecture.resnet", "technique.convolution"),
    ),
    Entry(
        id="architecture.swin",
        title="Swin Transformer",
        what="A vision transformer that works at several resolutions, like a convolutional network.",
        meaning="Attention is computed inside small windows that shift between layers, and patches are "
        "merged between stages to build a pyramid of feature maps. Position uses a relative bias table.",
        why="Its multi-scale features suit detection and segmentation, where plain ViTs are awkward.",
        links=(
            arxiv(
                "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows (2021)", "2103.14030"
            ),
            docs("swin"),
        ),
        related=("architecture.vit", "technique.relative_position_bias"),
    ),
    Entry(
        id="architecture.mamba",
        title="Mamba",
        what="A sequence model built on selective state spaces instead of attention.",
        meaning="Blocks contain a convolution and a state-space mixer, with no attention matrices at all.",
        why="Its cost grows linearly with sequence length, where attention's grows quadratically.",
        links=(
            arxiv("Mamba: Linear-Time Sequence Modeling with Selective State Spaces (2023)", "2312.00752"),
            docs("mamba"),
        ),
        related=("technique.self_attention",),
    ),
    Entry(
        id="architecture.stable_diffusion",
        title="Stable Diffusion",
        what="The open latent diffusion image generator, and the layout most diffusion pipelines share.",
        meaning="A pipeline of separate networks in sub-folders: text encoders that read the prompt, a "
        "denoiser (a U-Net in versions 1, 2 and XL; a transformer in version 3 and Flux) that removes "
        "noise from a latent image while attending to the prompt, and a VAE that turns the result into "
        "pixels. A scheduler, with no weights, controls the steps.",
        why="It made high-quality image generation runnable on consumer hardware and open to modification.",
        links=(
            arxiv("High-Resolution Image Synthesis with Latent Diffusion Models (2021)", "2112.10752"),
            arxiv(
                "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis (2023)",
                "2307.01952",
            ),
            arxiv(
                "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (2024)", "2403.03206"
            ),
            ("Diffusers documentation", "https://huggingface.co/docs/diffusers/index"),
        ),
        related=(
            "technique.latent_diffusion",
            "technique.unet",
            "technique.vae",
            "technique.diffusion_transformer",
        ),
    ),
]

# config.json ``model_type`` (or GGUF ``general.architecture``) -> architecture entry
MODEL_TYPES = {
    "llama": "architecture.llama",
    "mistral": "architecture.mistral",
    "mixtral": "architecture.mixtral",
    "gemma": "architecture.gemma",
    "gemma2": "architecture.gemma",
    "gemma3": "architecture.gemma",
    "gemma3_text": "architecture.gemma",
    "qwen2": "architecture.qwen2",
    "qwen3": "architecture.qwen2",
    "phi": "architecture.phi3",
    "phi3": "architecture.phi3",
    "gpt2": "architecture.gpt2",
    "bert": "architecture.bert",
    "roberta": "architecture.roberta",
    "xlm-roberta": "architecture.roberta",
    "distilbert": "architecture.distilbert",
    "deberta": "architecture.deberta",
    "deberta-v2": "architecture.deberta",
    "modernbert": "architecture.modernbert",
    "t5": "architecture.t5",
    "mt5": "architecture.t5",
    "umt5": "architecture.t5",
    "bart": "architecture.bart",
    "mbart": "architecture.bart",
    "vit": "architecture.vit",
    "deit": "architecture.vit",
    "dinov2": "architecture.dinov2",
    "clip": "architecture.clip",
    "siglip": "architecture.siglip",
    "llava": "architecture.llava",
    "llava_next": "architecture.llava",
    "whisper": "architecture.whisper",
    "wav2vec2": "architecture.wav2vec2",
    "hubert": "architecture.wav2vec2",
    "resnet": "architecture.resnet",
    "convnext": "architecture.convnext",
    "convnextv2": "architecture.convnext",
    "swin": "architecture.swin",
    "swinv2": "architecture.swin",
    "mamba": "architecture.mamba",
}

# Techniques that belong to a design but leave no trace in its files (they are
# wiring, not weights or settings), listed so they can be shown as "typical".
TYPICAL = {
    "architecture.llama": ("technique.pre_norm", "technique.residual"),
    "architecture.mistral": ("technique.pre_norm", "technique.residual"),
    "architecture.mixtral": ("technique.pre_norm", "technique.residual"),
    "architecture.gemma": ("technique.pre_norm", "technique.residual"),
    "architecture.qwen2": ("technique.pre_norm", "technique.residual"),
    "architecture.phi3": ("technique.pre_norm", "technique.residual"),
    "architecture.gpt2": ("technique.pre_norm", "technique.residual"),
    "architecture.modernbert": ("technique.pre_norm", "technique.residual"),
    "architecture.vit": ("technique.pre_norm", "technique.residual"),
    "architecture.dinov2": ("technique.pre_norm", "technique.residual"),
    "architecture.whisper": ("technique.pre_norm", "technique.residual", "technique.sinusoidal_positions"),
    "architecture.bert": ("technique.residual",),
    "architecture.roberta": ("technique.residual",),
    "architecture.distilbert": ("technique.residual",),
    "architecture.t5": ("technique.pre_norm", "technique.residual"),
    "architecture.resnet": ("technique.residual",),
    "architecture.stable_diffusion": ("technique.groupnorm", "technique.residual"),
}
