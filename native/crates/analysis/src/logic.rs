//! How data becomes this model, step by step, in terms of this model's own numbers.
//!
//! The Code tab gives the program; this explains what the program does. Each step says what happens,
//! names the part of this model it happens in, and points to the code cell and the tabs to look at.

use modeldive_core::{obj, Json, Result, Source, TensorInfo};

use crate::anatomy::{dimensions, family};
use crate::scan::thousands;
use crate::{codegen, experts};

const EMBEDDING_HINTS: [&str; 6] = ["embed_tokens", "wte", "token_embd", "word_embeddings", "tok_embeddings", "embed"];
const HEAD_HINTS: [&str; 4] = ["lm_head", "output.weight", "embed_out", "decoder.weight"];

fn diffusion_part(name: &str) -> &'static str {
    match name.trim_end_matches(['_', '2', '3']) {
        "text_encoder" => "reads your prompt and turns it into vectors the generator can follow",
        "tokenizer" => "splits the prompt into tokens for the text encoder",
        "transformer" | "unet" => "the generator itself: it removes noise from the picture, a little at each step",
        "vae" => "squeezes pictures into a small grid of numbers (latents) and turns latents back into pictures",
        "scheduler" => "decides how much noise is removed at each step; it has no weights",
        "image_encoder" => "reads a reference image and turns it into vectors the generator can follow",
        _ => "a part of the pipeline",
    }
}

fn number(v: i64) -> String {
    if v < 0 {
        format!("-{}", thousands(v.unsigned_abs()))
    } else {
        thousands(v as u64)
    }
}

/// The largest matrix whose name carries one of the hints.
fn table<'a>(source: &'a dyn Source, hints: &[&str], rows: Option<i64>) -> Option<&'a TensorInfo> {
    source
        .tensors()
        .iter()
        .filter(|t| t.shape.len() == 2 && hints.iter().any(|h| t.name.to_lowercase().contains(h)) && rows.is_none_or(|r| t.shape.contains(&(r as u64))))
        .fold(None, |best: Option<&TensorInfo>, t| if best.is_some_and(|b| b.numel() >= t.numel()) { best } else { Some(t) })
}

struct Step {
    title: String,
    text: String,
    facts: Vec<(String, String)>,
    cell: Option<String>,
    links: Vec<(String, String, Option<String>)>,
    knowledge: Vec<String>,
}

impl Step {
    fn new(title: &str, text: String) -> Step {
        Step { title: title.into(), text, facts: vec![], cell: None, links: vec![], knowledge: vec![] }
    }
    fn facts(mut self, facts: &[(&str, String)]) -> Step {
        self.facts = facts.iter().map(|(l, v)| (l.to_string(), v.clone())).collect();
        self
    }
    fn cell(mut self, cell: Option<&str>) -> Step {
        self.cell = cell.map(str::to_string);
        self
    }
    fn link(mut self, tab: &str, label: &str, tensor: Option<&str>) -> Step {
        self.links.push((tab.into(), label.into(), tensor.map(str::to_string)));
        self
    }
    fn knowledge(mut self, ids: &[&str]) -> Step {
        self.knowledge = ids.iter().map(|s| s.to_string()).collect();
        self
    }
    fn to_json(&self, titles: &[(String, String)]) -> Json {
        obj! {
            "title" => self.title.clone(),
            "text" => self.text.clone(),
            "facts" => Json::Array(self.facts.iter().map(|(l, v)| obj! { "label" => l.clone(), "value" => v.clone() }).collect()),
            "cell" => self.cell.clone(),
            "links" => Json::Array(self.links.iter().map(|(t, l, n)| obj! { "tab" => t.clone(), "label" => l.clone(), "tensor" => n.clone() }).collect()),
            "knowledge" => self.knowledge.clone(),
            "cell_title" => self.cell.as_ref().and_then(|c| titles.iter().find(|(id, _)| id == c).map(|(_, t)| t.clone())),
        }
    }
}

fn training_steps(source: &dyn Source, cells: &[String], total: u64, target: &str, loss_knowledge: &[&str]) -> Vec<Step> {
    let has = |c: &'static str| cells.iter().any(|x| x == c).then_some(c);
    let size: u64 = source.tensors().iter().map(|t| t.nbytes).sum();
    let mut dtypes: Vec<&str> = source.tensors().iter().map(|t| t.dtype.as_str()).collect();
    dtypes.sort();
    dtypes.dedup();
    vec![
        Step::new(
            "The prediction is scored against the data",
            format!("This is where the data does its work. For every position, the model's output is compared with {target}. The result is one number, the loss: small when the model was right and confident, large when it was wrong. Nothing else tells the model what to learn; whatever it ends up knowing, it learned because it lowered this number."),
        )
        .cell(has("train"))
        .knowledge(loss_knowledge),
        Step::new(
            "Every weight is nudged to do better",
            format!("From the loss, the code works out for each of the {} parameters whether raising or lowering it slightly would have made the loss smaller, and moves each a tiny step that way. One such step changes almost nothing. The model is the sum of a very large number of them, over all of the data, and often over it several times.", thousands(total)),
        )
        .facts(&[("Parameters adjusted at every step", thousands(total))])
        .cell(has("train"))
        .link("health", "What training left behind: the scale and spread of every layer", None)
        .link("weights", "Open any tensor to see its values and spectrum", None)
        .knowledge(&["concept.distribution", "concept.spectrum"]),
        Step::new(
            "The weights are written to a file",
            "When training stops, the parameters are saved under the names the code gave them. That file is what you opened here: no data and no code, only the numbers the steps above arrived at. This is also why the recipe cannot be read back from it: the file is the result, not the record.".into(),
        )
        .facts(&[
            ("Tensors in this model", thousands(source.tensors().len() as u64)),
            ("Stored as", dtypes.iter().take(4).copied().collect::<Vec<_>>().join(", ")),
            ("Size", format!("{:.2} GB", size as f64 / 1e9)),
        ])
        .cell(has("save"))
        .link("overview", "What is in the file", None)
        .link("code", "The code that performs these steps", None)
        .knowledge(&["concept.dtype", "format.safetensors", "concept.quantization"]),
    ]
}

fn language_steps(source: &dyn Source, tokens: bool, cells: &[String]) -> Vec<Step> {
    let has = |c: &'static str| cells.iter().any(|x| x == c).then_some(c);
    let dims = dimensions(&source.config(), &source.metadata());
    let total: u64 = source.tensors().iter().map(|t| t.numel()).sum();
    let embedding = table(source, &EMBEDDING_HINTS, dims.vocabulary);
    let head = table(source, &HEAD_HINTS, dims.vocabulary);
    let moe = experts::find(source);
    let is_moe = moe.get("is_moe").and_then(Json::as_bool) == Some(true);
    let unknown = || "unknown".to_string();
    let vocab_text = match dims.vocabulary {
        Some(v) => format!("This model knows {} tokens.", number(v)),
        None => "The size of the vocabulary is fixed before training starts.".into(),
    };
    let mut steps = vec![
        Step::new(
            "Text is cut into tokens",
            format!("The model never sees letters. A tokenizer cuts every text into pieces it knows, tokens, and replaces each with its number. {vocab_text} The training data becomes one very long list of these numbers, cut into examples of a fixed length."),
        )
        .facts(&[
            ("Vocabulary", dims.vocabulary.map_or_else(unknown, number)),
            ("Longest text it can read", dims.context.map_or_else(unknown, |c| format!("{} tokens", number(c)))),
            ("Token names readable here", if tokens { "yes".into() } else { "no (tokenizer missing)".into() }),
        ])
        .cell(has("tokenizer").or(has("data")))
        .link("live", "See your own text as tokens", None)
        .knowledge(&["concept.tokens", "concept.vocabulary", "technique.subword_tokenizer"]),
    ];
    let mut embed_step = Step::new(
        "Each token becomes a vector",
        format!(
            "A table holds one row of numbers for every token. Reading a token means looking up its row{}. Before training these rows are random; training moves them until tokens used alike sit close together. This table is the first thing in the file that the data shapes.",
            dims.width.map_or_else(String::new, |w| format!(", {} numbers long", number(w)))
        ),
    )
    .cell(has("architecture"))
    .knowledge(&["concept.tensor", "concept.row_meaning"]);
    if let Some(e) = embedding {
        embed_step = embed_step
            .facts(&[
                ("The table", e.name.clone()),
                ("Its shape", e.shape.iter().map(|&s| thousands(s)).collect::<Vec<_>>().join(" × ")),
                ("Share of all parameters", format!("{:.1}%", e.numel() as f64 / total.max(1) as f64 * 100.0)),
            ])
            .link("weights", "Open the table and its embedding space", Some(&e.name))
            .link("map", "See how large it is beside the rest", None);
    }
    steps.push(embed_step);

    let mixing = match dims.heads {
        Some(h) => format!("attention, where each token reads from earlier tokens through {h} heads at once"),
        None => "attention, where each token reads from earlier tokens".into(),
    };
    let top_k = moe.get("top_k").and_then(Json::as_i64);
    let thinking = if is_moe {
        format!(
            "a set of {} feed-forward experts, of which a small router picks {} for each token",
            moe.get("experts").and_then(Json::as_i64).unwrap_or(0),
            top_k.map_or_else(|| "a few".to_string(), |k| k.to_string())
        )
    } else {
        "a feed-forward block that reworks each token's vector on its own".into()
    };
    let layers_text = dims.layers.map_or_else(|| "The model is a stack of layers. ".to_string(), |l| format!("The model is a stack of {l} layers. "));
    let mut facts = vec![
        ("Layers", dims.layers.map_or_else(unknown, number)),
        ("Attention heads per layer", dims.heads.map_or_else(unknown, number)),
        ("Feed-forward width", dims.feed_forward.map_or_else(unknown, number)),
    ];
    if is_moe {
        facts.push((
            "Experts per layer",
            format!("{}, {} used per token", moe.get("experts").and_then(Json::as_i64).unwrap_or(0), top_k.map_or_else(|| "?".to_string(), |k| k.to_string())),
        ));
    }
    let mut layers = Step::new(
        "The vectors pass up through the layers",
        format!("{layers_text}Each one does two things: {mixing}, and {thinking}. Every layer adds its result to the vector it was given, so the vector that leaves the top carries everything the layers worked out. Almost all of the model's parameters are in these layers."),
    )
    .facts(&facts)
    .cell(has("architecture"))
    .link("architecture", "The design and the papers behind each technique", None)
    .link("map", "Every layer's weights at once", None);
    if is_moe {
        layers = layers.link("experts", "Compare the experts", None);
    }
    layers = layers.link("live", "Watch a text pass through the layers in 3D", None);
    layers.knowledge = ["technique.self_attention", "technique.residual"].iter().map(|s| s.to_string()).collect();
    if is_moe {
        layers.knowledge.extend(["technique.moe".to_string(), "concept.router".to_string()]);
    }
    steps.push(layers);

    let tied = head.is_none();
    let mut predict = Step::new(
        "The top vector becomes a prediction",
        format!(
            "The vector at the top of the stack is compared with every token in the vocabulary, giving each a score; the scores become probabilities for what comes next. {}",
            if tied { "This model reuses the embedding table for that comparison, so no separate output layer is stored." } else { "A separate output layer holds one row per token for that comparison." }
        ),
    )
    .facts(&[("Output layer", head.map_or_else(|| "shared with the embedding table".to_string(), |h| h.name.clone()))])
    .cell(has("architecture"))
    .link("live", "See the probabilities for the next token, and how each layer builds them", None);
    if let Some(h) = head {
        predict = predict.link("weights", "Open the output layer", Some(&h.name));
    }
    predict.knowledge = ["concept.next_token", "concept.logit_lens"].iter().map(|s| s.to_string()).collect();
    if tied {
        predict.knowledge.push("technique.tied_embeddings".into());
    }
    steps.push(predict);
    steps.extend(training_steps(source, cells, total, "the token that really came next in the data", &["concept.next_token"]));
    steps
}

fn encoder_steps(source: &dyn Source, tokens: bool, cells: &[String]) -> Vec<Step> {
    let has = |c: &'static str| cells.iter().any(|x| x == c).then_some(c);
    let config = source.config();
    let dims = dimensions(&config, &source.metadata());
    let total: u64 = source.tensors().iter().map(|t| t.numel()).sum();
    let embedding = table(source, &EMBEDDING_HINTS, dims.vocabulary);
    let (_, task_kind) = codegen::task(&config);
    let has_mlm_head = task_kind == "masked"
        || source
            .tensors()
            .iter()
            .any(|t| {
                let n = t.name.to_lowercase();
                n.contains("cls.predictions") || n.contains("lm_head") || n.contains("vocab_projector")
            });
    let unknown = || "unknown".to_string();
    let vocab_text = match dims.vocabulary {
        Some(v) => format!("This encoder knows {} tokens.", number(v)),
        None => "The size of the vocabulary is fixed before training starts.".into(),
    };
    let mut steps = vec![
        Step::new(
            "Text is cut into tokens",
            format!("A tokenizer splits the input text into pieces it knows and maps each to a token number. {vocab_text} During masked language modelling, a random subset of positions is hidden behind a mask token so the encoder must infer them from surrounding context."),
        )
        .facts(&[
            ("Vocabulary", dims.vocabulary.map_or_else(unknown, number)),
            ("Longest text it can read", dims.context.map_or_else(unknown, |c| format!("{} tokens", number(c)))),
            ("Token names readable here", if tokens { "yes".into() } else { "no (tokenizer missing)".into() }),
        ])
        .cell(has("tokenizer").or(has("data")))
        .knowledge(&["concept.tokens", "concept.vocabulary", "technique.subword_tokenizer"]),
    ];
    let mut embed_step = Step::new(
        "Each token becomes a vector",
        format!(
            "An embedding table looks up one vector per token{}. Positional information is combined with these vectors so the encoder knows where every token sits in the sequence.",
            dims.width.map_or_else(String::new, |w| format!(", {} numbers long", number(w)))
        ),
    )
    .cell(has("architecture"))
    .knowledge(&["concept.tensor", "concept.row_meaning"]);
    if let Some(e) = embedding {
        embed_step = embed_step
            .facts(&[
                ("The table", e.name.clone()),
                ("Its shape", e.shape.iter().map(|&s| thousands(s)).collect::<Vec<_>>().join(" × ")),
                ("Share of all parameters", format!("{:.1}%", e.numel() as f64 / total.max(1) as f64 * 100.0)),
            ])
            .link("weights", "Open the table and its embedding space", Some(&e.name))
            .link("map", "See how large it is beside the rest", None);
    }
    steps.push(embed_step);

    let mixing = match dims.heads {
        Some(h) => format!("bidirectional self-attention through {h} heads, where every token reads from both earlier and later tokens at once"),
        None => "bidirectional self-attention, where every token reads from both earlier and later tokens at once".into(),
    };
    let layers_text = dims.layers.map_or_else(|| "The encoder is a stack of layers. ".to_string(), |l| format!("The encoder is a stack of {l} layers. "));
    steps.push(
        Step::new(
            "Bidirectional layers build contextual representations",
            format!("{layers_text}Each layer applies {mixing}, then a feed-forward block, adding its result back onto the residual stream. Because attention is unmasked, every token's vector absorbs context from the entire input."),
        )
        .facts(&[
            ("Layers", dims.layers.map_or_else(unknown, number)),
            ("Attention heads per layer", dims.heads.map_or_else(unknown, number)),
            ("Feed-forward width", dims.feed_forward.map_or_else(unknown, number)),
        ])
        .cell(has("architecture"))
        .link("architecture", "The design and the papers behind each technique", None)
        .link("map", "Every layer's weights at once", None)
        .knowledge(&["technique.self_attention", "technique.residual"]),
    );

    let (head_title, head_text, target) = if has_mlm_head {
        (
            "Masked positions are predicted from context",
            "At each hidden position, the top contextual vector is scored against the vocabulary to recover the missing token. Unlike a causal language model, the encoder uses both left and right context to fill in the blanks.".to_string(),
            "the original token that was masked out at each hidden position",
        )
    } else {
        (
            "Contextual vectors feed a downstream head",
            "This checkpoint stores a bidirectional encoder without a language-modelling output head. Its top vectors represent each token (or a pooled summary of the whole sequence) for retrieval, classification or fine-tuning.".to_string(),
            "the masked tokens during pre-training, or the task labels during fine-tuning",
        )
    };
    steps.push(
        Step::new(head_title, head_text)
            .cell(has("architecture"))
            .knowledge(&["concept.model_kind", "technique.self_attention"]),
    );
    steps.extend(training_steps(source, cells, total, target, &["concept.distribution"]));
    steps
}

fn enc_dec_steps(source: &dyn Source, tokens: bool, cells: &[String], fam: Option<&str>) -> Vec<Step> {
    let has = |c: &'static str| cells.iter().any(|x| x == c).then_some(c);
    let config = source.config();
    let dims = dimensions(&config, &source.metadata());
    let total: u64 = source.tensors().iter().map(|t| t.numel()).sum();
    let is_audio = fam == Some("architecture.whisper") || source.tensors().iter().any(|t| t.name.to_lowercase().contains("encoder.conv1"));
    let unknown = || "unknown".to_string();
    let input_step = if is_audio {
        Step::new(
            "Audio is turned into frames for the encoder",
            "A convolutional front end compresses the input spectrogram into a sequence of audio frames, which then enter the bidirectional encoder stack.".into(),
        )
        .facts(&[
            ("Model width", dims.width.map_or_else(unknown, number)),
            ("Vocabulary", dims.vocabulary.map_or_else(unknown, number)),
        ])
        .cell(has("data"))
        .knowledge(&["technique.audio_frontend", "concept.tensor"])
    } else {
        Step::new(
            "Source and target texts are tokenised",
            format!(
                "An encoder–decoder model reads pairs of sequences: an input sequence for the encoder and a target sequence for the decoder. {}",
                dims.vocabulary.map_or_else(
                    || "Both share a fixed token vocabulary.".into(),
                    |v| format!("Its vocabulary holds {} tokens.", number(v))
                )
            ),
        )
        .facts(&[
            ("Vocabulary", dims.vocabulary.map_or_else(unknown, number)),
            ("Token names readable here", if tokens { "yes".into() } else { "no (tokenizer missing)".into() }),
        ])
        .cell(has("tokenizer").or(has("data")))
        .knowledge(&["concept.tokens", "concept.vocabulary", "technique.subword_tokenizer"])
    };
    let enc_layers = config.get("encoder_layers").or_else(|| config.get("num_layers")).and_then(Json::as_i64).or(dims.layers);
    let dec_layers = config.get("decoder_layers").or_else(|| config.get("num_decoder_layers")).and_then(Json::as_i64).or(dims.layers);
    let mut steps = vec![
        input_step,
        Step::new(
            "The encoder reads the entire input bidirectionally",
            "Encoder layers use unmasked self-attention so every input position can read from every other position, producing a rich sequence of context vectors representing the whole source.".into(),
        )
        .facts(&[
            ("Encoder layers", enc_layers.map_or_else(unknown, number)),
            ("Width", dims.width.map_or_else(unknown, number)),
            ("Attention heads", dims.heads.map_or_else(unknown, number)),
        ])
        .cell(has("architecture"))
        .link("architecture", "The design and the papers behind each technique", None)
        .knowledge(&["technique.self_attention", "technique.residual"]),
        Step::new(
            "The decoder generates the output via cross-attention",
            "Decoder layers generate the target sequence one token at a time: causal self-attention reads earlier output tokens, cross-attention queries the encoder's representation of the source, and a feed-forward block refines each token before scoring the vocabulary.".into(),
        )
        .facts(&[
            ("Decoder layers", dec_layers.map_or_else(unknown, number)),
            ("Feed-forward width", dims.feed_forward.map_or_else(unknown, number)),
        ])
        .cell(has("architecture"))
        .link("map", "Every layer's weights at once", None)
        .knowledge(&["technique.cross_attention", "technique.self_attention", "concept.next_token"]),
    ];
    steps.extend(training_steps(source, cells, total, "the next token in the target sequence", &["concept.next_token"]));
    steps
}

fn ssm_steps(source: &dyn Source, tokens: bool, cells: &[String], fam: Option<&str>) -> Vec<Step> {
    let has = |c: &'static str| cells.iter().any(|x| x == c).then_some(c);
    let config = source.config();
    let dims = dimensions(&config, &source.metadata());
    let total: u64 = source.tensors().iter().map(|t| t.numel()).sum();
    let embedding = table(source, &EMBEDDING_HINTS, dims.vocabulary);
    let is_rwkv = fam == Some("architecture.rwkv") || source.tensors().iter().any(|t| t.name.to_lowercase().contains("time_decay"));
    let is_hybrid = matches!(fam, Some("architecture.jamba" | "architecture.nemotron"))
        || source.tensors().iter().any(|t| {
            let n = t.name.to_lowercase();
            n.contains("self_attn") || n.contains("q_proj")
        });
    let unknown = || "unknown".to_string();
    let mut steps = vec![
        Step::new(
            "Text is cut into tokens",
            format!(
                "A tokenizer splits text into token numbers{}. Like a transformer language model, the model reads sequences of token ids and predicts what comes next.",
                dims.vocabulary.map_or_else(String::new, |v| format!(" from a vocabulary of {} tokens", number(v)))
            ),
        )
        .facts(&[
            ("Vocabulary", dims.vocabulary.map_or_else(unknown, number)),
            ("Token names readable here", if tokens { "yes".into() } else { "no (tokenizer missing)".into() }),
        ])
        .cell(has("tokenizer").or(has("data")))
        .knowledge(&["concept.tokens", "concept.vocabulary", "technique.subword_tokenizer"]),
    ];
    let mut embed_step = Step::new(
        "Each token becomes a vector",
        format!(
            "An embedding table turns each token id into a vector{}.",
            dims.width.map_or_else(String::new, |w| format!(" of {} numbers", number(w)))
        ),
    )
    .cell(has("architecture"))
    .knowledge(&["concept.tensor", "concept.row_meaning"]);
    if let Some(e) = embedding {
        embed_step = embed_step
            .facts(&[
                ("The table", e.name.clone()),
                ("Its shape", e.shape.iter().map(|&s| thousands(s)).collect::<Vec<_>>().join(" × ")),
            ])
            .link("weights", "Open the embedding table", Some(&e.name));
    }
    steps.push(embed_step);

    let (mix_title, mix_text, mix_knowledge): (&str, String, &[&str]) = if is_rwkv {
        (
            "Linear recurrent layers update a running state",
            "Instead of quadratic softmax attention over a growing KV cache, each RWKV layer updates a fixed-size recurrent state through time-mixing (receptance, key, value and learned decay) followed by channel-mixing. Inference takes constant memory per step at any context length.".into(),
            &["technique.rwkv", "technique.residual"],
        )
    } else if is_hybrid {
        (
            "Hybrid state-space and attention layers process the sequence",
            "Most layers are selective state-space (Mamba) blocks that fold each token into a compact fixed-size state in linear time, while periodic attention layers attend directly across earlier tokens for sharp long-range recall.".into(),
            &["technique.ssm", "technique.self_attention", "technique.residual"],
        )
    } else {
        (
            "Selective state-space layers update a running state",
            "Instead of computing all-pairs attention matrices, each layer runs a short local convolution and a selective state-space recurrence whose transitions adapt to the current token. Memory stays constant per token and compute grows linearly with sequence length.".into(),
            &["technique.ssm", "technique.residual"],
        )
    };
    steps.push(
        Step::new(mix_title, mix_text)
            .facts(&[
                ("Layers", dims.layers.map_or_else(unknown, number)),
                ("Width", dims.width.map_or_else(unknown, number)),
            ])
            .cell(has("architecture"))
            .link("architecture", "The design and the papers behind each technique", None)
            .link("map", "Every layer's weights at once", None)
            .knowledge(mix_knowledge),
    );
    steps.push(
        Step::new(
            "The top vector predicts the next token",
            "After the final normalisation, an output projection scores every token in the vocabulary to turn the state into next-token probabilities.".into(),
        )
        .cell(has("architecture"))
        .knowledge(&["concept.next_token"]),
    );
    steps.extend(training_steps(source, cells, total, "the token that really came next in the sequence", &["concept.next_token"]));
    steps
}

fn bio_steps(source: &dyn Source, cells: &[String]) -> Vec<Step> {
    let has = |c: &'static str| cells.iter().any(|x| x == c).then_some(c);
    let dims = dimensions(&source.config(), &source.metadata());
    let total: u64 = source.tensors().iter().map(|t| t.numel()).sum();
    let embedding = table(source, &EMBEDDING_HINTS, dims.vocabulary);
    let unknown = || "unknown".to_string();
    let mut steps = vec![
        Step::new(
            "Protein sequences become amino-acid tokens",
            format!(
                "Instead of natural-language subwords, each amino-acid residue (A, C, D, …) and special token maps to an integer id in a compact biological alphabet{}.",
                dims.vocabulary.map_or_else(String::new, |v| format!(" of {} tokens", number(v)))
            ),
        )
        .facts(&[
            ("Alphabet size", dims.vocabulary.map_or_else(unknown, number)),
            ("Max sequence length", dims.context.map_or_else(unknown, |c| format!("{} residues", number(c)))),
        ])
        .cell(has("data"))
        .knowledge(&["architecture.esm", "concept.vocabulary"]),
    ];
    let mut embed_step = Step::new(
        "Each residue becomes a vector",
        format!(
            "An embedding lookup assigns every amino acid a dense vector{} that the transformer refines with evolutionary and structural context.",
            dims.width.map_or_else(String::new, |w| format!(" of {} numbers", number(w)))
        ),
    )
    .cell(has("architecture"))
    .knowledge(&["concept.tensor", "concept.row_meaning"]);
    if let Some(e) = embedding {
        embed_step = embed_step
            .facts(&[("The table", e.name.clone()), ("Its shape", e.shape.iter().map(|&s| thousands(s)).collect::<Vec<_>>().join(" × "))])
            .link("weights", "Open the residue embedding table", Some(&e.name));
    }
    steps.push(embed_step);
    steps.push(
        Step::new(
            "Bidirectional attention captures residue co-evolution",
            format!(
                "{}Every residue attends to every other residue across the entire protein chain (often with rotary positional encoding). Pairs of residues that touch in the folded 3D structure co-evolve across species, leaving strong statistical patterns in the attention heads.",
                dims.layers.map_or_else(String::new, |l| format!("The protein language model stacks {l} transformer layers. "))
            ),
        )
        .facts(&[
            ("Layers", dims.layers.map_or_else(unknown, number)),
            ("Attention heads per layer", dims.heads.map_or_else(unknown, number)),
            ("Width", dims.width.map_or_else(unknown, number)),
        ])
        .cell(has("architecture"))
        .link("architecture", "The design and the papers behind each technique", None)
        .link("map", "Every layer's weights at once", None)
        .knowledge(&["technique.self_attention", "technique.rope", "architecture.esm"]),
    );
    steps.push(
        Step::new(
            "Masked residues and structural representations are predicted",
            "During pre-training, masked positions along the sequence are scored over the amino-acid alphabet to reconstruct the hidden residues; the resulting hidden states and attention maps also predict contacts, variant effects and 3D structure.".into(),
        )
        .cell(has("architecture"))
        .knowledge(&["architecture.esm", "concept.distribution"]),
    );
    steps.extend(training_steps(source, cells, total, "the true amino acid at each masked residue", &["concept.distribution"]));
    steps
}

fn pipeline_steps(source: &dyn Source, cells: &[String]) -> Vec<Step> {
    let config = source.config();
    let total: u64 = source.tensors().iter().map(|t| t.numel()).sum::<u64>().max(1);
    let components = config.get("components").and_then(Json::as_object).map(<[_]>::to_vec).unwrap_or_default();
    let index = config.get("model_index").and_then(Json::as_object).map(<[_]>::to_vec).unwrap_or_default();
    let names: Vec<String> = if components.is_empty() { index } else { components }.into_iter().map(|(k, _)| k).filter(|k| !k.starts_with('_')).collect();
    let sizes: Vec<(String, u64)> = names
        .iter()
        .map(|n| (n.clone(), source.tensors().iter().filter(|t| t.name.starts_with(&format!("{n}/"))).map(|t| t.numel()).sum()))
        .collect();
    let size = |n: &str| sizes.iter().find(|(k, _)| k == n).map_or(0, |(_, s)| *s);
    let parts: Vec<(String, String)> = names
        .iter()
        .map(|n| {
            let share = if size(n) > 0 { format!(" ({:.0}% of the parameters)", size(n) as f64 / total as f64 * 100.0) } else { String::new() };
            (n.clone(), format!("{}{share}", diffusion_part(n)))
        })
        .collect();
    let generator = ["transformer", "unet"]
        .iter()
        .find(|n| size(n) > 0)
        .map(|n| n.to_string())
        .or_else(|| config.get("_class_name").and_then(Json::as_str).map(str::to_string));
    let alone = names.is_empty();
    let mut first = Step::new(
        if alone { "One part of a larger pipeline" } else { "Several models work together" },
        format!(
            "{}They are usually trained separately too, and often only the generator is trained for a new pipeline while the others are reused.",
            if alone {
                "An image or video generator is not one network but a pipeline: separate models, each trained for its own job, run one after another. What you opened is one of them. "
            } else {
                "This is not one network but a pipeline: separate models, each trained for its own job, run one after another. "
            }
        ),
    )
    .link("overview", "The parts and their sizes", None)
    .link("architecture", "The design and its papers", None)
    .knowledge(&["technique.latent_diffusion", "technique.vae"]);
    first.facts = parts;
    let mut steps = vec![
        first,
        Step::new(
            "Pictures are squeezed into latents",
            "Training on raw pixels would be far too costly. A separate model, the VAE, first squeezes each picture (or each frame) into a small grid of numbers called latents, and can turn latents back into pictures. Everything the generator learns, it learns about latents.".into(),
        )
        .knowledge(&["technique.vae", "technique.latent_diffusion"]),
        Step::new(
            "Noise is added, and the generator learns to remove it",
            "For every training picture, the code picks a random amount of noise and mixes it into the latents. The generator is shown the noisy latents, the amount of noise and the caption, and must say what the noise was. Having learned to undo a little noise at every strength, it can start from pure noise and work its way to a picture that fits a prompt.".into(),
        )
        .facts(&[("The generator", generator.unwrap_or_else(|| "not identified".into()))])
        .cell(cells.iter().any(|c| c == "architecture").then_some("architecture"))
        .link("map", "The generator's layers at once", None)
        .link("weights", "Browse its tensors", None)
        .knowledge(&["technique.diffusion_transformer", "technique.unet", "technique.cross_attention"]),
    ];
    steps.extend(training_steps(source, cells, total, "the noise or flow velocity added to the latents", &["technique.latent_diffusion"]));
    steps
}

fn generic_steps(source: &dyn Source, cells: &[String]) -> Vec<Step> {
    let total: u64 = source.tensors().iter().map(|t| t.numel()).sum();
    let largest = source.tensors().iter().max_by_key(|t| t.numel());
    let mut layer_facts = vec![("Tensors", thousands(source.tensors().len() as u64))];
    if let Some(largest) = largest {
        layer_facts.push((
            "Largest",
            format!("{} ({})", largest.name, largest.shape.iter().map(|&s| thousands(s)).collect::<Vec<_>>().join(" × ")),
        ));
    }
    let mut steps = vec![
        Step::new(
            "Data goes in as numbers",
            "Whatever the model works on, it reaches the model as arrays of numbers. This file does not say what its inputs are, so that part cannot be described here.".into(),
        )
        .cell(cells.iter().any(|c| c == "data").then_some("data"))
        .link("overview", "What the file does say about itself", None)
        .knowledge(&["concept.tensor", "concept.model_kind"]),
        Step::new(
            "The numbers pass through the layers",
            "Each layer multiplies its input by its weights and passes the result on. The layers and their shapes are all in the file; how they are connected is not, because a weights file stores the numbers but not the program that uses them.".into(),
        )
        .facts(&layer_facts)
        .cell(cells.iter().any(|c| c == "architecture").then_some("architecture"))
        .link("weights", "Browse every tensor", None)
        .link("map", "All of them at once", None)
        .link("graph", "The graph, if the format stores one", None)
        .knowledge(&["concept.module_breakdown"]),
    ];
    steps.extend(training_steps(source, cells, total, "the answer the data says is right", &["concept.distribution"]));
    steps
}

/// The steps from data to this model, with this model's own numbers and where to look further.
pub fn explain(source: &dyn Source, has_tokens: bool) -> Result<Json> {
    let generated = codegen::generate(source)?;
    let cell_list = generated.get("cells").and_then(Json::as_array).unwrap_or(&[]).to_vec();
    let cells: Vec<String> = cell_list.iter().filter_map(|c| c.get("id").and_then(Json::as_str).map(str::to_string)).collect();
    let titles: Vec<(String, String)> = cell_list
        .iter()
        .filter_map(|c| Some((c.get("id")?.as_str()?.to_string(), c.get("title")?.as_str()?.to_string())))
        .collect();
    let config = source.config();
    let (fam, _) = family(source);
    let fam_str = fam.as_deref();
    let (_, task_kind) = codegen::task(&config);
    let model_type = config.get("model_type").and_then(Json::as_str).unwrap_or("").to_lowercase();
    let is_pipeline = config.get("components").is_some()
        || config.get("model_index").is_some()
        || config.get("_class_name").is_some()
        || matches!(fam_str, Some("architecture.stable_diffusion" | "architecture.flux" | "architecture.sd3" | "architecture.video_diffusion"));
    let is_bio = fam_str == Some("architecture.esm") || model_type.starts_with("esm");
    let is_ssm = matches!(fam_str, Some("architecture.mamba" | "architecture.mamba2" | "architecture.rwkv" | "architecture.jamba"))
        || model_type == "nemotron_h"
        || config.get("ssm_state_size").is_some()
        || config.get("mamba_d_state").is_some();
    let is_enc_dec = matches!(fam_str, Some("architecture.t5" | "architecture.bart" | "architecture.whisper"))
        || config.get("is_encoder_decoder").and_then(Json::as_bool) == Some(true)
        || task_kind == "seq2seq";
    let is_encoder = matches!(
        fam_str,
        Some("architecture.bert" | "architecture.roberta" | "architecture.distilbert" | "architecture.deberta" | "architecture.modernbert")
    ) || task_kind == "masked";

    let (shape, steps) = if is_pipeline {
        ("pipeline", pipeline_steps(source, &cells))
    } else if is_bio {
        ("bio", bio_steps(source, &cells))
    } else if is_ssm {
        ("ssm", ssm_steps(source, has_tokens, &cells, fam_str))
    } else if is_enc_dec {
        ("enc_dec", enc_dec_steps(source, has_tokens, &cells, fam_str))
    } else if is_encoder {
        ("encoder", encoder_steps(source, has_tokens, &cells))
    } else if dimensions(&config, &source.metadata()).vocabulary.is_some() {
        ("language", language_steps(source, has_tokens, &cells))
    } else {
        ("other", generic_steps(source, &cells))
    };
    let summary = match shape {
        "language" => "Text is turned into numbers, the numbers pass through the layers, the model guesses the next token, and every weight is nudged whenever the guess is wrong. Repeated over the whole of the data, that is all of it.",
        "encoder" => "Text is turned into tokens, bidirectional layers let every token read the full surrounding context, masked positions (or task outputs) are predicted, and every weight is nudged to reduce the error.",
        "enc_dec" => "An encoder reads the entire source input bidirectionally, a decoder generates the target one token at a time using cross-attention to the encoder, and every weight is nudged whenever a target token is missed.",
        "ssm" => "Text is turned into token vectors, linear-time recurrent or state-space layers fold each token into a fixed-size running state to predict what comes next, and every weight is nudged whenever the guess is wrong.",
        "bio" => "Protein sequences are mapped to amino-acid tokens, bidirectional transformer layers learn evolutionary patterns across residues to predict masked amino acids, and every weight is nudged to lower the reconstruction loss.",
        "pipeline" => "Images or video frames are compressed into latents by a VAE, noise is mixed in, and the denoiser (UNet or Diffusion Transformer) is nudged whenever it misjudges that noise or flow velocity.",
        _ => "Data goes in as numbers, passes through the layers, and every weight is nudged whenever the output is wrong. Repeated over the whole of the data, that is all of it.",
    };
    Ok(obj! {
        "shape" => shape,
        "summary" => summary,
        "steps" => Json::Array(steps.iter().map(|s| s.to_json(&titles)).collect()),
        "approach" => generated.get("approach").cloned().unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    struct MockSource {
        cfg: Json,
        infos: Vec<TensorInfo>,
    }

    impl Source for MockSource {
        fn path(&self) -> &Path {
            Path::new("mock.safetensors")
        }
        fn format(&self) -> String {
            "safetensors".into()
        }
        fn config(&self) -> Json {
            self.cfg.clone()
        }
        fn tensors(&self) -> &[TensorInfo] {
            &self.infos
        }
        fn read_range(&self, _: &str, _: u64, _: u64) -> Result<Vec<f32>> {
            unreachable!()
        }
    }

    fn tensor(name: &str, shape: Vec<u64>) -> TensorInfo {
        let nbytes = shape.iter().product::<u64>() * 2;
        TensorInfo::new(name, shape, "bfloat16", nbytes)
    }

    #[test]
    fn explain_branches_prose_by_true_model_family() {
        let cases: &[(&str, Json, &str)] = &[
            ("encoder", obj! { "model_type" => "bert", "architectures" => vec!["BertForMaskedLM"], "vocab_size" => 30522, "hidden_size" => 768, "num_hidden_layers" => 12 }, "bidirectional"),
            ("enc_dec", obj! { "model_type" => "t5", "architectures" => vec!["T5ForConditionalGeneration"], "is_encoder_decoder" => true, "vocab_size" => 32128, "d_model" => 512 }, "cross-attention"),
            ("ssm", obj! { "model_type" => "mamba2", "vocab_size" => 50280, "hidden_size" => 768, "num_hidden_layers" => 24, "ssm_state_size" => 128 }, "state-space"),
            ("bio", obj! { "model_type" => "esm", "vocab_size" => 33, "hidden_size" => 480, "num_hidden_layers" => 12 }, "amino-acid"),
            ("pipeline", obj! { "model_index" => obj! { "_class_name" => "FluxPipeline" } }, "latents"),
            ("language", obj! { "model_type" => "llama", "architectures" => vec!["LlamaForCausalLM"], "vocab_size" => 32000, "hidden_size" => 512, "num_hidden_layers" => 4 }, "next token"),
        ];
        for (expected_shape, cfg, keyword) in cases {
            let src = MockSource {
                cfg: cfg.clone(),
                infos: vec![tensor("model.embed_tokens.weight", vec![100, 16])],
            };
            let out = explain(&src, true).unwrap();
            assert_eq!(out.get("shape").and_then(Json::as_str), Some(*expected_shape));
            let summary = out.get("summary").and_then(Json::as_str).unwrap_or("").to_lowercase();
            assert!(summary.contains(keyword), "shape={expected_shape} summary={summary:?} missing {keyword:?}");
        }
    }
}
