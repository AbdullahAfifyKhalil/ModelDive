"""Knowledge entries for the Graph and Probe tabs and the tools behind them."""

from ..core.knowledge import Entry, Reading

ENTRIES = [
    Entry(
        id="feature.graph",
        title="Graph",
        what="The model drawn as a diagram, in one of two embedded third-party viewers: Netron or Model "
        "Explorer. Switch between them at the top of the tab.",
        meaning="For formats that store the computation (ONNX) you see the real data flow: operations as "
        "boxes, connected by the tensors that pass between them. Weights-only formats (safetensors, GGUF, "
        "MLX, PyTorch checkpoints) contain no graph, so the viewers can only lay out the tensors "
        "themselves, without connections.",
        why="A diagram is the quickest way to understand an unfamiliar architecture, when the file "
        "contains one.",
        how="Netron holds the whole model in browser memory, so a large model takes time to load and needs "
        "that much free RAM. Model Explorer is given only a description of the graph, never the weights, so "
        "it opens instantly at any size.",
        related=("tool.netron", "tool.model_explorer", "concept.onnx_graph", "format.onnx"),
    ),
    Entry(
        id="tool.netron",
        title="Netron",
        what="An open-source viewer for neural network files, and the most widely used tool for "
        "looking at model architectures.",
        meaning="Click a node to see its attributes and weights. Use 'Open in its own tab' for more room.",
        why="It understands a very wide range of formats and operator types, and shows fine detail for "
        "each node.",
        how="Netron parses the model inside the browser, so the whole file is held in browser memory. "
        "ModelDive feeds it large files in 256 MB pieces, using Netron's own large-file reader, so the "
        "only limit is your free RAM; a multi-gigabyte model takes a little while to load. If memory is "
        "tight, use Model Explorer. Needs the 'netron' extra. Netron's usage reporting is switched off here and "
        "the viewer is not allowed to contact any outside server.",
        related=("feature.graph", "tool.model_explorer"),
        links=(("Netron", "https://github.com/lutzroeder/netron"),),
    ),
    Entry(
        id="tool.model_explorer",
        title="Model Explorer",
        what="Google's open-source graph viewer, built for very large models. It shows a graph as nested "
        "layers that you expand step by step.",
        meaning="Double-click a group to open it; the breadcrumb and the outline on the side show where "
        "you are. For an ONNX model the groups follow the exporter's node names and the edges are the real "
        "tensors. For a weights-only model it shows a map of the tensors grouped by module, with no "
        "connections, because the file does not record any.",
        why="It works at any model size. ModelDive reads the file on disk and sends the viewer only the "
        "structure, so a 50 GB model opens as easily as a small one.",
        how="Only Model Explorer's web app is used; ModelDive builds the graph and serves it. Needs the "
        "'explorer' extra. The viewer is not allowed to contact any outside server.",
        related=("feature.graph", "tool.netron", "concept.onnx_graph"),
        links=(("Model Explorer", "https://github.com/google-ai-edge/model-explorer"),),
    ),
    Entry(
        id="feature.code",
        title="Code",
        what="The program that would produce this model: code that builds its architecture with fresh "
        "weights and trains it on data you supply, laid out in cells like a notebook.",
        meaning="A weights file is the result of running a program on data. This tab writes that program "
        "back out. Where the model came with a configuration naming an architecture the transformers library "
        "implements, the architecture cell builds exactly that, forward pass included, and the remaining "
        "cells load text, train with a standard loop and save in the original layout. Where there is only a "
        "bare file (a GGUF, a checkpoint, a pipeline of several models), the layers are declared from the "
        "tensor names and shapes: every parameter is there under its real name, but how data flows between "
        "the layers is not recorded in weights and is left for you to write.",
        why="It answers 'how was this made?' in the most concrete form there is, and gives you a starting "
        "point to train the same architecture on your own data, change it, or shrink it.",
        how="Check it runs the architecture cell and compares every tensor it creates, by name and shape, "
        "with the file. An exact match means the code builds this model's architecture. 'Same size, other "
        "names' means your installed library keeps some weights under different names than the file does and "
        "converts when loading. 'Also holds tensors the library does not create' means the file carries a few "
        "weights the library ignores. Be clear about what code cannot give back: the numbers in the original also "
        "depend on the learning rate and schedule, batch size, the order of the data, the random seed and "
        "even the hardware, none of which a weights file records. With the same data and a similar recipe "
        "you get a model of the same kind and shape that behaves similarly, not the identical numbers. "
        "Training a large model also needs the hardware and time its authors used.",
        related=("feature.architecture", "format.safetensors", "tool.transformers"),
    ),
    Entry(
        id="feature.generate",
        title="Generate",
        what="Runs an image or video generator on a prompt and shows what happens inside while the picture forms.",
        meaning="A generator does not write a picture from left to right. It begins with random noise and, over "
        "a number of steps, removes a little of the noise each time, steered by your prompt, until a picture "
        "remains. Three things can be watched while it does so: the picture taking shape step by step, which "
        "blocks of the generator do the most work at which step, and which parts of the picture each word of "
        "the prompt is drawn into. The work is done on latents, a small grid of numbers standing for the "
        "picture, which a separate model (the VAE) turns into pixels only at the end.",
        why="It makes visible what is otherwise only a result: when the layout is decided, when detail is added, "
        "which layers matter early and late, and whether a word in the prompt is actually being used.",
        how="Needs the 'generate' extra and a model in the diffusers folder layout. Every step runs the whole "
        "generator, so time grows with the number of steps and with the size of the picture; a video costs "
        "roughly as many pictures as it has frames. Start small (few steps, a small picture, a handful of "
        "frames) and raise them once it works. Models of many billions of parameters need a great deal of "
        "memory, and a step can take minutes on a laptop. ModelDive never runs code that ships inside a model "
        "folder, so pipelines that need their own code cannot be run.",
        related=(
            "chart.denoising",
            "chart.block_work",
            "chart.prompt_attention",
            "technique.latent_diffusion",
            "technique.vae",
            "tool.diffusers",
        ),
        links=(
            (
                "Denoising Diffusion Probabilistic Models",
                "https://arxiv.org/abs/2006.11239",
            ),
            (
                "High-Resolution Image Synthesis with Latent Diffusion Models",
                "https://arxiv.org/abs/2112.10752",
            ),
        ),
    ),
    Entry(
        id="chart.denoising",
        title="The picture forming",
        what="The state of the picture after each step of noise removal, from pure noise to the finished result.",
        meaning="Each small picture shows the latents at that step. Latents have more channels than a picture "
        "has colours and no fixed meaning as colours, so the three directions in which the final latents differ "
        "most are shown as red, green and blue: shapes and layout are faithful, colours are not. The finished "
        "picture beside them is the real one, decoded by the VAE. The line chart shows how far each step moved "
        "the latents: large moves early, when the overall layout is being settled, and small ones late, when "
        "only detail changes, is the usual pattern.",
        why="It shows when things are decided. If the composition is fixed after a third of the steps, later "
        "steps only refine it, which is why fewer steps often give nearly the same picture.",
        how="Drag the step slider or press Play. While a run is in progress the latest step is shown as it "
        "arrives. For a video the latents of the middle frame are shown.",
        related=("feature.generate", "technique.latent_diffusion", "technique.vae"),
    ),
    Entry(
        id="chart.block_work",
        title="Which blocks work when",
        what="A grid with one row per step and one column per block of the generator, coloured by how much that "
        "block changed the picture's representation at that step.",
        meaning="The value is the size of the change a block made to what it was given, relative to the size of "
        "what it was given. A dark column is a block that does a lot throughout; a dark patch in one corner is a "
        "block that matters only early (noisy) or only late (nearly clean). Blocks are found by their shape, as "
        "whatever contains an attention module, and are listed in the order the generator runs them.",
        why="It shows where the model's effort goes over the course of a generation, which is the first thing to "
        "know before pruning, caching or fine-tuning only part of a generator.",
        how="Hover a cell for the block's name and the exact value. When the generator runs twice per step "
        "(once following the prompt and once ignoring it, for guidance), the first run is the one recorded.",
        related=(
            "feature.generate",
            "technique.diffusion_transformer",
            "technique.unet",
            "technique.residual",
        ),
    ),
    Entry(
        id="chart.prompt_attention",
        title="What each word draws",
        what="For each word of the prompt, a map of the picture showing where the generator attended to that word.",
        meaning="The generator reads the prompt through attention: every patch of the picture looks at the "
        "prompt's tokens and takes more from some than others. A bright area on a word's map is where the "
        "picture drew on that word, so the map for 'cat' should light up where the cat is. Each map is stretched "
        "between that word's own lowest and highest value, so it shows where the word is used more than "
        "elsewhere even when the difference is small; the percentage beside a word says how much of the "
        "attention it took overall. Maps are averaged over the generator's attention layers and heads.",
        why="It shows whether and where a word is being used. A word whose map is flat or scattered is being "
        "ignored, which is the usual reason part of a prompt does not appear in the result.",
        how="Click a word to see its map over the finished picture, and move the step slider to see it change "
        "as the picture forms. In generators that mix text and picture in one attention (most recent "
        "transformer generators), the share among prompt tokens is worked out from the layer's own queries and "
        "keys without the positional rotation, so treat those maps as a good approximation. Token pieces, not "
        "whole words, are listed, because that is what the model reads.",
        related=("feature.generate", "technique.cross_attention", "concept.attention", "concept.tokens"),
        links=(
            (
                "Prompt-to-Prompt Image Editing with Cross Attention Control",
                "https://arxiv.org/abs/2208.01626",
            ),
            (
                "What the DAAM: Interpreting Stable Diffusion Using Cross Attention",
                "https://arxiv.org/abs/2210.04885",
            ),
        ),
    ),
    Entry(
        id="tool.diffusers",
        title="diffusers",
        what="Hugging Face's open-source library of image, video and audio generators and the pieces they are made of.",
        meaning="ModelDive uses it to assemble a generator from its folder (text encoder, generator, VAE and "
        "scheduler) and to run the steps. What you see inside is recorded by ModelDive's own hooks on the model "
        "diffusers builds.",
        why="It implements a very wide range of generators behind one interface, so they can be run without "
        "model-specific code.",
        how="Installed by the 'generate' extra. A model must be in the diffusers folder layout, with a "
        "model_index.json naming its parts, and the installed version must know its pipeline.",
        related=("feature.generate",),
        links=(("diffusers", "https://github.com/huggingface/diffusers"),),
    ),
    Entry(
        id="feature.lab",
        title="Lab",
        what="A weight-only analysis laboratory: mathematics on the stored weights and the documented "
        "architecture, with the model never built or run.",
        meaning="Every other tab that shows behaviour does it by running the model. This one does not: no "
        "prompts, no activations, no outputs. It reads the checkpoint a slice at a time inside a memory budget "
        "and reports measurements (statistics, singular spectra), connected-weight circuits for supported "
        "architectures (the QK matching form and the OV writing map of each attention head, and the path from a "
        "source token through a head to the output vocabulary), composition between heads, and comparisons with "
        "declared patterns. Each result states its method, scope, assumptions and what it leaves out, and "
        "carries a status that keeps apart what was measured, approximated, undefined, unsupported or over "
        "budget. Labels such as 'association-like candidate' are research hypotheses with their counterevidence "
        "beside them, never probabilities.",
        why="It asks what can be learned about a model from its weights alone. That is a research question, and "
        "the laboratory is a way to test it reproducibly, not an answer to it. It does not measure "
        "intelligence or knowledge, and it does not say what can safely be removed.",
        how="Choose tensors with a pattern, or heads and source tokens with half-open ranges (0:2 means 0 and "
        "1), set the memory budget, and run. A selection that matches nothing is an error; nothing is chosen "
        "in its place. Read 'Not analysed, and why' as carefully as the measurements. The same analyses, plus "
        "checkpoint comparison and a self-checking demo, are available from the llm-diving command; the "
        "methods and limits are written up in docs/lab.md. Head analyses need an architecture with a verified "
        "adapter; other models get statistics and spectra only.",
        related=(
            "feature.weights",
            "concept.spectrum",
            "concept.attention_head",
            "feature.architecture",
            "feature.compare",
        ),
        links=(
            (
                "A Mathematical Framework for Transformer Circuits",
                "https://transformer-circuits.pub/2021/framework/index.html",
            ),
            ("Editing Models with Task Arithmetic", "https://arxiv.org/abs/2212.04089"),
            ("Finding Structure with Randomness", "https://arxiv.org/abs/0909.4061"),
        ),
    ),
    Entry(
        id="feature.logic",
        title="Logic",
        what="The story of how data became this model, one step at a time, told with this model's own numbers.",
        meaning="The Code tab gives the program; this tab says what the program does and why. Each step "
        "covers one stage on the way from raw data to the file you opened: cutting text into tokens, looking "
        "up a vector for each, passing the vectors through the layers, turning the result into a prediction, "
        "scoring it against the data, nudging every weight, and saving. Beside each step are the facts for "
        "this model (which table, how many layers, how many parameters), the code cell that carries it out, "
        "and the tabs where you can see the result for yourself. An image or video generator gets its own "
        "account, because it learns by removing noise, not by predicting tokens.",
        why="Every other tab shows a part. This one shows how the parts follow from one another, so that a "
        "number seen elsewhere, such as the shape of a table or the count of experts, has a place in the whole.",
        how="Read it top to bottom once, then use the links: each opens the tab, and where possible the exact "
        "tensor, that the step is about. The '?' beside a step opens the fuller explanation of each idea it "
        "uses. Facts marked unknown are ones the file does not record.",
        related=("feature.code", "feature.architecture", "feature.live", "concept.tokens"),
    ),
    Entry(
        id="feature.probe",
        title="Probe",
        what="Runs a piece of text through the model and records what happens inside: which tokens "
        "each layer attends to, and what each layer would predict.",
        meaning="This is the only part of ModelDive that executes the model rather than reading its "
        "weights. Results depend on the text you enter, so try contrasting prompts.",
        why="Weights say what a model could do; a probe shows what it actually does with a specific "
        "input, which is where most interpretability work starts.",
        how="Loads the model with the transformers library on the CPU, using local files only. It "
        "works for language models in the Hugging Face folder layout and is slow for large ones. "
        "Prompts are cut to 48 tokens.",
        related=("concept.tokens", "concept.attention", "concept.logit_lens", "tool.transformers"),
    ),
    Entry(
        id="feature.live",
        title="Live",
        what="Runs the model one token at a time, shows what happens inside at each step, and lets you "
        "change how it runs while you watch.",
        meaning="Type some text and look inside: you see the tokens the model is considering next, how "
        "that prediction builds up layer by layer, and which earlier tokens each attention head is "
        "reading. Then intervene: pick the next token yourself, switch heads or layers off, or steer the "
        "model towards a concept. Whenever a control is on, the prediction is shown next to what the "
        "unmodified model would have said, so the effect of each change is visible.",
        why="Reading weights shows what a model is; this shows what it does, and lets you test ideas "
        "about why. Switching a part off and seeing the answer change is the most direct evidence there "
        "is that the part matters.",
        how="The model is loaded as a PyTorch model and run on the GPU if there is one (Apple or NVIDIA), "
        "otherwise the CPU. Hugging Face folders load directly; GGUF files are dequantised by transformers; "
        "MLX models are rebuilt from their decoded weights. While text is being continued the model's "
        "cache is reused, so each new token costs one small step. Text can be up to 1,024 tokens. ONNX "
        "models run through ONNX Runtime and offer predictions and continuation only: an ONNX file is a "
        "compiled graph with no named layers to look into or switch off.",
        related=(
            "concept.next_token",
            "concept.ablation",
            "concept.steering",
            "concept.logit_lens",
            "feature.probe",
        ),
    ),
    Entry(
        id="concept.engine",
        title="Engine",
        what="The software that actually runs the model in the Live tab. Which ones are offered depends on "
        "the model's format and on what is installed on this machine.",
        meaning="There are two kinds. PyTorch and MLX load the model as separate layers, so they can show "
        "its inside and apply the controls. llama.cpp, Ollama and ONNX Runtime run the model as a sealed "
        "unit: they report what it predicts and can continue text, but cannot show layers or switch "
        "anything off. PyTorch runs on an NVIDIA GPU (CUDA), an Apple GPU, an Intel GPU or the CPU, and "
        "converts quantised files to full precision first, which needs more memory. MLX, llama.cpp and "
        "Ollama run quantised files as they are stored, so they suit models too large to convert.",
        why="It lets each person use the hardware they have: a large quantised model that will not fit "
        "in memory as a PyTorch model can still be run and explored natively.",
        how="For an MLX model the native MLX engine is the default; for everything else it is PyTorch, "
        "because it shows the most. Ollama is offered for models opened from your Ollama library, and "
        "needs Ollama to be running.",
        related=("feature.live", "format.gguf", "format.mlx", "concept.quantization"),
        links=(
            ("mlx-lm", "https://github.com/ml-explore/mlx-lm"),
            ("llama-cpp-python", "https://github.com/abetlen/llama-cpp-python"),
            ("Ollama", "https://github.com/ollama/ollama"),
        ),
    ),
    Entry(
        id="concept.ablation",
        title="Switching parts off",
        what="Removing one component's contribution, a single attention head or a whole layer's attention "
        "or feed-forward block, and running the model without it. Researchers call this ablation.",
        meaning="Each square in the switchboard is one attention head; its shade shows how sharply that "
        "head is focused on a single earlier token right now. Click a square to switch the head off, or "
        "use the buttons at the end of a row for the whole layer. If the prediction barely moves, that "
        "part was not needed for this input. If it changes a lot, it was. Many parts are redundant, so "
        "switching off one head often does little.",
        why="It is a direct test of what a component does, in place of guessing from its attention pattern.",
        how="By default a switched-off part outputs its usual average, measured on a few plain "
        "sentences: this removes the information it would have added for your text while keeping the "
        "rest of the model in familiar territory. The alternative, outputting nothing (zeros), is "
        "blunter: zero is a value the following layers never saw in training, so part of any effect is "
        "the shock of the missing signal. Compare the two with the switch above the board.",
        related=("feature.live", "technique.self_attention", "concept.attention_head"),
        links=(("Are Sixteen Heads Really Better than One? (2019)", "https://arxiv.org/abs/1905.10650"),),
    ),
    Entry(
        id="concept.steering",
        title="Steering",
        what="Pushing the model's internal state in a chosen direction while it runs, so its output "
        "shifts towards a concept without changing the prompt or the weights.",
        meaning="Give two short texts that differ in the quality you care about, such as 'I love this' "
        "and 'I hate this'. The difference between how the model represents them at one layer becomes a "
        "direction, which is then added at that layer on every step. Strength is measured against the "
        "model's own activations, so it means the same for every model and layer: 1 is a push as large as "
        "a typical activation, a negative value pushes the opposite way, and 0 is off. Around 0.25 to "
        "0.75 changes the tone while keeping the text coherent; well above 1 the push overwhelms the "
        "prompt. Middle layers usually work best.",
        why="It shows that concepts exist as directions inside the model, and that behaviour can be "
        "changed by moving along them.",
        how="This is activation addition. The direction is taken at the last token of each text, after "
        "the chosen layer, and added at every position.",
        related=("feature.live", "concept.ablation", "technique.residual"),
        links=(
            (
                "Steering Language Models With Activation Engineering (2023)",
                "https://arxiv.org/abs/2308.10248",
            ),
        ),
    ),
    Entry(
        id="concept.temperature",
        title="Temperature",
        what="A setting that controls how the next token is picked from the model's predictions when "
        "text is continued automatically.",
        meaning="At 0 the most likely token is always chosen, so the same text always continues the same "
        "way. Higher values pick less likely tokens more often: around 0.7 gives varied but sensible "
        "text, above 1 it becomes erratic. It does not change the probabilities shown, only the choice.",
        why="It is the main knob behind how predictable or creative generated text is.",
        related=("concept.next_token", "feature.live"),
    ),
    Entry(
        id="tool.transformers",
        title="transformers and PyTorch",
        what="The Hugging Face library for loading and running models, and the PyTorch framework it runs on.",
        meaning="ModelDive uses them only for the Probe tab. Everything else works without them.",
        why="They can load almost any published language model, which lets the Probe tab support many "
        "architectures without model-specific code.",
        how="Needs the 'runtime' extra, which is a large download.",
        related=("feature.probe",),
        links=(("transformers", "https://github.com/huggingface/transformers"),),
    ),
    Entry(
        id="tool.gguf",
        title="gguf package",
        what="The reference Python library for the GGUF format, maintained alongside llama.cpp.",
        meaning="ModelDive reads GGUF files itself, but uses this package to decode quantised tensors "
        "back into ordinary numbers. Without it, quantised tensors are listed but cannot be analysed.",
        why="There are over twenty quantisation schemes and new ones are added regularly; the "
        "reference implementation is the dependable way to decode them.",
        how="Needs the 'gguf' extra.",
        related=("concept.quantization", "format.gguf"),
        links=(("gguf on PyPI", "https://pypi.org/project/gguf/"),),
    ),
    Entry(
        id="concept.tokens",
        title="Tokens",
        what="The pieces a language model splits text into before processing it: whole words, parts of "
        "words, punctuation and spaces.",
        meaning="A middle dot marks a leading space and a return arrow a line break, so '·capital' is "
        "the word with a space before it. The model never sees letters, only these pieces.",
        why="Everything in the Probe tab is per token: attention runs between tokens and predictions "
        "are made one token at a time.",
        related=("concept.attention", "concept.logit_lens"),
    ),
    Entry(
        id="concept.attention",
        title="Attention",
        what="How much each token draws on every other token when a layer builds its representation.",
        meaning="Each row is a token and sums to 1. The columns show where that token's attention "
        "goes; darker is more. In a language model the upper-right triangle is always empty, because "
        "a token cannot look at tokens that come after it. A dark first column is common: many heads "
        "park their attention on the first token when they have nothing to do.",
        why="It is the most direct view of how information moves between positions, for example which "
        "earlier word a pronoun is linked to.",
        how="Attention shows where information could flow, not how much it mattered to the output, so "
        "treat it as a clue rather than an explanation.",
        related=("concept.attention_head", "concept.tokens", "feature.probe"),
        links=(("Attention is not Explanation", "https://arxiv.org/abs/1902.10186"),),
    ),
    Entry(
        id="concept.attention_head",
        title="Layers and heads",
        what="Each layer of a transformer has several attention heads working in parallel, each with "
        "its own pattern.",
        meaning="The average over heads gives the overall picture for a layer; individual heads are "
        "sharper and often specialised. Early layers tend to attend to neighbouring tokens, later "
        "ones to more distant, meaning-related tokens.",
        why="Individual heads are where recognisable behaviours live, such as copying the previous "
        "token or linking a verb to its subject.",
        how="For large models only the per-layer average is returned, to keep the result small.",
        related=("concept.attention",),
    ),
    Entry(
        id="chart.flow",
        title="The model at work, in 3D",
        what="A picture of the whole text passing through the model. Tokens run along one axis and layers rise "
        "along another, so each dot is one token's vector after one layer. An arc joins a token to an earlier "
        "token it is reading from in that layer.",
        meaning="A language model keeps one vector per token and rewrites it layer after layer; the only way "
        "information moves from one token to another is attention. So the arcs are the traffic: where they "
        "gather, a token is collecting what it needs, and the last token gathers the most because the next "
        "word is predicted from it. Arc thickness is the attention weight averaged over the layer's heads, and "
        "only each token's three strongest sources above 8% are drawn. Reads of the very first token are hidden "
        "unless you ask for them: almost every token attends to it heavily, as a neutral resting place, and "
        "those arcs bury the informative ones. Dot colour is how much the layer "
        "changed that token's vector relative to its size: dark bands across a level are layers doing a lot of "
        "work. The orange label beside the last token is what the model would say next if it stopped at the "
        "layer shown, so playing the layers shows the answer forming. In a mixture-of-experts model, hovering "
        "a dot also names the experts that token was sent to.",
        why="Tables of heads and layers show one token's view. This shows every token at once, which is what "
        "lets you see routes: a name read by a verb in an early layer, then both read by the last token later on.",
        how="Play the layers to watch one step build up, or drag the slider. Click a dot to follow a single "
        "token and hide every other arc. Watch it write lets the model add one token at a time and plays each "
        "step, so you see the picture grow as text is produced. Controls you set in the switchboard apply here "
        "too. It is drawn for texts up to 96 tokens. Averaging over heads hides what individual heads do, and "
        "attention says where a token looked, not what it took from there; use the switchboard to test whether "
        "a link matters.",
        related=(
            "feature.live",
            "concept.attention",
            "concept.logit_lens",
            "technique.residual",
            "concept.ablation",
        ),
    ),
    Entry(
        id="concept.logit_lens",
        title="Logit lens",
        what="A view of the model's prediction at every layer, as if it had to answer after that layer "
        "instead of at the end.",
        meaning="Each column is a position in the prompt and each row a layer, final layer at the top. "
        "A cell shows the token that layer would predict to come next at that position; darker cells "
        "are more confident. Read a column from bottom to top to watch a prediction form. Early "
        "layers often show nonsense, which is expected.",
        why="It shows where in the network a prediction is decided: whether the answer appears early "
        "and is carried through, or emerges only in the last few layers.",
        how="Each layer's hidden state is passed through the model's final normalisation and output "
        "layer. This assumes all layers share one representation space, which holds only roughly, "
        "especially for early layers.",
        related=("concept.next_token", "concept.tokens", "feature.probe"),
        links=(
            (
                "Interpreting GPT: the logit lens",
                "https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens",
            ),
        ),
    ),
    Entry(
        id="concept.next_token",
        title="Most likely next tokens",
        what="The model's actual prediction: the five tokens it considers most likely to follow your "
        "prompt, with their probabilities.",
        meaning="This is the output of the final layer for the last position, the same distribution a "
        "text generator samples from.",
        why="It grounds the rest of the Probe tab: the logit lens above shows how the model arrived at "
        "this answer.",
        readings=(
            Reading(
                0.2, "A low top probability: the model is uncertain and several continuations are plausible."
            ),
            Reading(0.7, "A clear favourite, with real alternatives."),
            Reading(None, "The model is confident about what comes next."),
        ),
        related=("concept.logit_lens",),
    ),
]
