"""Knowledge entries for the Overview tab, file formats and basic vocabulary."""

from ..core.knowledge import Entry, Reading

ENTRIES = [
    # -- features ---------------------------------------------------------------
    Entry(
        id="feature.overview",
        title="Overview",
        what="A one-page summary of the model, built from the file's header without reading any weights.",
        meaning="Start here to confirm you opened what you think you opened: the right architecture, "
        "size and precision.",
        why="Model files are opaque. Before analysing anything it is worth knowing how big the model is, "
        "what kind it is, and whether it has been quantised.",
        related=("metric.parameters", "concept.model_kind", "concept.dtype", "concept.module_breakdown"),
    ),
    Entry(
        id="feature.architecture",
        title="Architecture",
        what="How the model is built: its family, its dimensions, the techniques it uses, and the papers "
        "and documentation for each.",
        meaning="'How it is built' gives the blueprint and the model's key numbers. 'Techniques' lists "
        "each building block with the evidence it was found from: 'config' and 'weights' are things "
        "read from this model's own files, while 'typical' marks design choices that belong to the "
        "architecture but leave no trace in a file. 'Papers and documentation' links the sources.",
        why="A weights file tells you what a model's numbers are, not why it is shaped that way. This "
        "connects the tensors you see in the other tabs to the ideas behind them.",
        how="Nothing is looked up online. Techniques are recognised from the config, file metadata, "
        "tensor names and shapes, and the tokenizer; papers come from a built-in library and from any "
        "arXiv links in the model's own card.",
        related=("concept.model_kind", "concept.config", "technique.self_attention", "architecture.llama"),
    ),
    # -- overview numbers -------------------------------------------------------
    Entry(
        id="concept.tensor",
        title="Tensor",
        what="A named block of numbers: a vector, a matrix or a higher-dimensional array. A model's "
        "weights are stored as a few hundred to a few thousand tensors.",
        meaning="The name says where it sits in the network (for example layers.3.self_attn.q_proj.weight "
        "is the query projection of attention in layer 3) and the shape says how big it is.",
        why="Tensors are the unit everything else in ModelDive works on: each one can be inspected, "
        "measured and compared on its own.",
        related=("metric.parameters", "metric.tensors", "feature.weights"),
    ),
    Entry(
        id="metric.parameters",
        title="Parameters",
        what="The total count of individual numbers the model has learned, summed over every tensor.",
        meaning="This is the usual measure of model size: 135M is tiny for a language model, 7B is a "
        "mid-sized one, and 70B and up is large. K, M and B mean thousand, million and billion.",
        why="Parameter count drives memory use, speed and, loosely, capability. It is also the quickest "
        "check that a file is the model its name claims.",
        how="Computed from tensor shapes in the file header, so it is exact and instant. Buffers stored "
        "alongside the weights (such as position indices) are counted too.",
        related=("metric.size", "metric.bits_per_weight"),
    ),
    Entry(
        id="metric.size",
        title="Size of weights",
        what="The bytes the tensor data takes up on disk, excluding headers, tokenizer and metadata.",
        meaning="Roughly the memory needed just to load the model. Divide by the parameter count to get "
        "bits per weight, which shows how much the model has been compressed.",
        why="It tells you whether a model will fit in your RAM or VRAM before you try to run it.",
        related=("metric.parameters", "metric.bits_per_weight", "concept.quantization"),
    ),
    Entry(
        id="metric.tensors",
        title="Tensors",
        what="How many separately named tensors the file contains.",
        meaning="Mostly a function of depth: each layer contributes a fixed handful of tensors. Two files "
        "of the same architecture should have the same count.",
        why="A mismatch against the expected count is a quick sign of a missing layer, an extra adapter, "
        "or a partial download.",
        related=("concept.tensor",),
    ),
    Entry(
        id="concept.model_kind",
        title="Model type",
        what="ModelDive's identification of what the model is for (language, vision, audio, video, "
        "multimodal or generation) and its architecture.",
        meaning="The line under the heading says what the call was based on. A config file or file "
        "metadata is reliable. A call marked 'heuristic' was guessed from tensor names and can be wrong.",
        why="The same analyses apply to every model, but knowing the type tells you what the tensors "
        "represent and which extra tools (such as the Probe tab) can be used.",
        how="Checked in order: a diffusers pipeline class, the config.json model_type, GGUF metadata, "
        "the inputs of an ONNX graph, and finally patterns in tensor names.",
        related=("concept.config", "concept.metadata"),
    ),
    Entry(
        id="concept.module_breakdown",
        title="Where the parameters are",
        what="The model's parameters grouped by top-level component, largest first.",
        meaning="In a language model most parameters sit in the stack of layers, with the token "
        "embedding table a large second. In small models the embeddings can dominate.",
        why="It shows what you are actually paying for in memory, and where pruning or quantisation "
        "would save the most.",
        how="Tensor names are split on dots and slashes and summed by their first component. A lone "
        "wrapper such as 'model' is skipped so the breakdown shows what is inside it.",
        related=("feature.weights", "metric.parameters"),
    ),
    Entry(
        id="concept.dtype",
        title="Data types",
        what="The numeric format each tensor is stored in, with how much of the model uses each one.",
        meaning="float32 is full precision. float16 and bfloat16 are half precision and the usual way "
        "models are shipped. Names like Q4_K or Q8_0 are quantised formats that pack each weight into "
        "a few bits. int64 entries are usually bookkeeping buffers, not learned weights.",
        why="The data type determines file size and how faithfully the stored weights match the "
        "originally trained ones.",
        related=("metric.bits_per_weight", "concept.quantization", "concept.bfloat16"),
    ),
    Entry(
        id="metric.bits_per_weight",
        title="Bits per weight",
        what="The average number of bits used to store each parameter of a given data type.",
        meaning="Lower means more compression and more loss of precision.",
        why="It is the fairest single number for comparing how aggressively two files of the same "
        "model have been quantised.",
        how="Bytes times eight, divided by the number of parameters of that type.",
        readings=(
            Reading(3, "Very aggressive quantisation. Expect a visible drop in output quality."),
            Reading(5, "Typical 4-bit quantisation: a large size saving for a small quality cost."),
            Reading(9, "Light quantisation (5 to 8 bit). Usually hard to tell from the original."),
            Reading(17, "Half precision (16-bit floats). The standard way models are distributed."),
            Reading(None, "Full precision or wider. Nothing has been compressed."),
        ),
        related=("concept.quantization", "concept.dtype", "metric.size"),
    ),
    Entry(
        id="concept.quantization",
        title="Quantisation",
        what="Storing weights with fewer bits than they were trained with, to make the model smaller "
        "and faster.",
        meaning="A scheme like Q4_K stores about 4.5 bits per weight by grouping weights into blocks "
        "that share a scale. ModelDive decodes these back to ordinary numbers before analysing them, "
        "so the statistics describe the values the model will actually compute with.",
        why="Quantisation is why a model that needs 14 GB at half precision can run in 4 GB. Looking at "
        "the dequantised values shows what that compression did to each layer.",
        how="GGUF schemes are decoded with the reference gguf package, which needs the 'gguf' extra. MLX "
        "quantisation is decoded by ModelDive itself.",
        related=("metric.bits_per_weight", "format.gguf", "format.mlx", "concept.dtype"),
        links=(("GGUF quantisation types", "https://huggingface.co/docs/hub/gguf#quantization-types"),),
    ),
    Entry(
        id="concept.bfloat16",
        title="bfloat16",
        what="A 16-bit floating-point format that keeps float32's full range but with less precision "
        "(about three significant digits).",
        meaning="Functionally equivalent to float16 for inspection purposes. Values are converted to "
        "float32 exactly before any statistics are computed.",
        why="It is the default storage type for many recent models because it trains more stably than "
        "float16.",
        related=("concept.dtype",),
    ),
    Entry(
        id="concept.onnx_graph",
        title="Computation graph",
        what="For ONNX files: the operations the model performs, counted by type, and its inputs and "
        "outputs.",
        meaning="The operator list is a fingerprint of the architecture: many MatMul and Softmax nodes "
        "mean a transformer, many Conv nodes a convolutional network. The input shapes say what the "
        "model expects to be fed; a name in place of a number is a dimension that can vary.",
        why="Unlike a bare weights file, an ONNX file contains the whole program, so this is the one "
        "format where ModelDive can describe the computation without running anything.",
        related=("format.onnx", "feature.graph", "tool.netron"),
    ),
    Entry(
        id="concept.metadata",
        title="File metadata",
        what="Key-value information stored in the weights file itself by whoever exported it.",
        meaning="In GGUF this is rich: architecture, context length, tokenizer and quantisation "
        "details. In safetensors it is usually just the framework name. Long arrays such as "
        "vocabularies are shown as a short preview.",
        why="It is the provenance of the file: what produced it and with what settings.",
        related=("concept.config", "format.gguf"),
    ),
    Entry(
        id="concept.config",
        title="Model config",
        what="The config.json found next to the weights: the hyperparameters that define the architecture.",
        meaning="Fields like hidden_size, num_hidden_layers and num_attention_heads describe the "
        "network's dimensions; they should agree with the tensor shapes you see in the Weights tab.",
        why="The weights alone do not say how they are wired together. The config does, and it is what "
        "frameworks read to rebuild the model.",
        related=("concept.metadata", "concept.model_kind", "format.directory"),
    ),
    # -- formats ----------------------------------------------------------------
    Entry(
        id="format.safetensors",
        title="Safetensors",
        what="A simple, safe file format for model weights: a JSON header listing every tensor, "
        "followed by the raw numbers.",
        meaning="It holds weights only, with no code and no description of the architecture.",
        why="It is the standard format on Hugging Face because, unlike a PyTorch checkpoint, opening one "
        "cannot execute anything, and tensors can be read individually without loading the whole file.",
        related=("format.pytorch", "format.directory"),
        links=(("Safetensors documentation", "https://huggingface.co/docs/safetensors"),),
    ),
    Entry(
        id="format.gguf",
        title="GGUF",
        what="The single-file format used by llama.cpp and tools built on it (Ollama, LM Studio). It "
        "bundles weights, tokenizer and settings.",
        meaning="GGUF files are usually quantised; the suffix in the file name (Q4_K_M, Q8_0) names "
        "the scheme. Different tensors in one file often use different schemes.",
        why="It is the most common format for running language models locally on a CPU or laptop GPU.",
        related=("concept.quantization", "metric.bits_per_weight", "concept.metadata"),
        links=(("GGUF specification", "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md"),),
    ),
    Entry(
        id="format.onnx",
        title="ONNX",
        what="An open format that stores a model as a graph of standard operations together with its "
        "weights.",
        meaning="ModelDive reads the weights (the graph's 'initializers') and summarises the graph. "
        "Large models keep their weights in a separate data file next to the .onnx file.",
        why="It is the usual interchange format for deploying models outside the framework they were "
        "trained in.",
        related=("concept.onnx_graph", "feature.graph"),
        links=(("ONNX", "https://onnx.ai/"),),
    ),
    Entry(
        id="format.pytorch",
        title="PyTorch checkpoint",
        what="A .pt, .pth, .bin or .ckpt file saved by PyTorch: a zip archive containing a Python "
        "pickle and the raw tensor data.",
        meaning="ModelDive lists and reads the tensors without unpickling the file, so nothing in it "
        "is executed. Extra items a training script saved (such as the epoch number) appear as "
        "metadata.",
        why="Loading a checkpoint the normal way runs whatever code its author embedded in it, which "
        "makes files from untrusted sources dangerous. Inspecting one here is safe.",
        how="The pickle is walked with an unpickler that resolves no globals: tensors become "
        "references into the archive and everything else becomes an inert placeholder.",
        related=("format.safetensors",),
        links=(("Pickle security", "https://huggingface.co/docs/hub/security-pickle"),),
    ),
    Entry(
        id="format.mlx",
        title="MLX",
        what="A model saved for MLX, Apple's machine-learning framework for Apple silicon. It is a "
        "folder with a config and weights in safetensors (or, in older exports, a .npz archive).",
        meaning="MLX models are usually quantised. A quantised layer is stored as three tensors: the "
        "weight packed into a few bits per value, plus 'scales' and 'biases' holding one pair of numbers "
        "per group of weights. ModelDive shows the weight decoded to its real values, with a type such as "
        "MLX_Q4 (4-bit), and lists the scales and biases beside it.",
        why="MLX is the usual way to run models natively on a Mac, and the '4bit' or '8bit' in a "
        "model's name refers to this quantisation.",
        how="Each weight is decoded as its packed integer times its group's scale, plus the group's bias. "
        "The bit width and group size come from the model's config.json. Decoding was checked against "
        "MLX's own implementation.",
        related=("concept.quantization", "metric.bits_per_weight", "format.safetensors", "format.npz"),
        links=(("MLX", "https://github.com/ml-explore/mlx"),),
    ),
    Entry(
        id="format.npz",
        title="NumPy archive",
        what="A .npz file: a zip archive holding one NumPy array per entry.",
        meaning="It holds named arrays only, with no architecture. Entries that contain Python objects "
        "rather than numbers are listed but never loaded, because loading them could run code.",
        why="It is the simplest way to save arrays from Python, and was the weights format of early MLX "
        "models.",
        related=("format.mlx", "format.safetensors"),
    ),
    Entry(
        id="format.directory",
        title="Model folder",
        what="A folder holding a model as several files: weight shards, a config and often a tokenizer.",
        meaning="Shards such as model-00001-of-00004 are merged into one list of tensors. In a "
        "diffusers pipeline each sub-folder (unet, vae, text_encoder) is a separate network and its "
        "tensors are prefixed with the folder name.",
        why="This is how models are laid out when downloaded from Hugging Face, so opening the folder "
        "shows the whole model rather than one piece of it.",
        how="When a folder has the same weights in several formats, only the safest one is read "
        "(safetensors before the others).",
        related=("concept.config", "format.safetensors"),
    ),
]
