//! For a beginner, every Tutorial lesson opens with one plain sentence and ends with one
//! question. The sentence is also the explanation shown with the answer, and `learn` is the
//! lesson of "Start here" that explains the idea from zero.

use super::facts::*;
use crate::glossary::Anim;
use crate::lang::{mark, tr};

pub(crate) struct Check {
    pub title: &'static str,
    pub plain: &'static str,
    pub anim: Anim,
    pub learn: &'static str,
    pub ask: &'static str,
    pub right: &'static str,
    pub wrong: &'static str,
}

const fn q(title: &'static str, anim: Anim, learn: &'static str, plain: &'static str, ask: &'static str, right: &'static str, wrong: &'static str) -> Check {
    Check { title, plain, anim, learn, ask, right, wrong }
}

pub(crate) fn of(title: &str) -> Option<&'static Check> {
    CHECKS.iter().find(|c| c.title == title)
}

pub(crate) const CHECKS: &[Check] = &[
    q(L_FILE, Anim::File, "model-file", mark("A model file is a big box of learned numbers."), mark("What fills this file?"), mark("Learned numbers"), mark("Ready answers")),
    q(L_TOKENS, Anim::Tokens, "tokens", mark("A model reads text in small pieces called tokens."), mark("What does the model read?"), mark("Pieces with numbers"), mark("Whole pages")),
    q(L_EMBED, Anim::Embed, "embeddings", mark("Each piece becomes a list of numbers. Similar words get similar lists."), mark("Which two sit close together?"), mark("Cat and dog"), mark("Cat and seven")),
    q(L_ATTN, Anim::Attention, "attention", mark("With attention, each word looks at the others and takes what it needs."), mark("What is attention for?"), mark("Bringing in other words"), mark("Checking the spelling")),
    q(L_HEADS, Anim::Heads, "heads", mark("Several heads look at the same words, each for something different."), mark("Why have many heads?"), mark("Each notices other things"), mark("In case one breaks")),
    q(L_FFN, Anim::Mlp, "layers", mark("After looking around, each word is worked on by itself."), mark("What does this block see?"), mark("One word at a time"), mark("The whole text")),
    q(L_MOE, Anim::Experts, "layers", mark("Many small networks wait, and only a few work on each word."), mark("Do all experts work on every word?"), mark("No, only the chosen few"), mark("Yes, always")),
    q(L_RESID, Anim::Residual, "block", mark("Every layer adds a little to what is already there."), mark("What does a layer do to the stream?"), mark("Adds to it"), mark("Wipes it clean")),
    q(L_POS, Anim::Rotary, "next-word", mark("The model must be told which word comes first."), mark("“Dog bites man” or “man bites dog”: what differs?"), mark("The order"), mark("The words")),
    q(L_OUT, Anim::Sampling, "temperature", mark("The model gives every token a chance, then one is drawn."), mark("What comes out last?"), mark("A chance for each token"), mark("A finished page")),
    q(L_QUANT, Anim::Quant, "quantise", mark("Rounding the numbers makes the file smaller."), mark("What is the price of rounding?"), mark("A little precision"), mark("The meaning of words")),
    q(L_ENCDEC, Anim::CrossAttention, "attention", mark("One half reads the input, the other half writes the output."), mark("Which half writes?"), mark("The decoder"), mark("The encoder")),
    q(L_SOUND, Anim::Spectrogram, "speech", mark("Sound becomes a picture: time across, pitch upwards."), mark("Where is a high note in it?"), mark("Near the top"), mark("At the left")),
    q(L_PATCHES, Anim::Patches, "pixels", mark("A picture is cut into small squares, read like words."), mark("What is one patch?"), mark("A small square of picture"), mark("A repair")),
    q(L_VOUT, Anim::Softmax, "loss", mark("At the end the network turns its numbers into an answer."), mark("What do the final chances add up to?"), mark("1"), mark("1,000")),
    q(L_CONV, Anim::Kernel, "filters", mark("A small window slides over the picture and looks for one pattern."), mark("What does one filter look for?"), mark("One small pattern"), mark("The whole picture")),
    q(L_RNN, Anim::Recurrent, "next-word", mark("It reads step by step and keeps a short memory."), mark("What travels from step to step?"), mark("Its memory"), mark("The file")),
    q(L_LAYERS, Anim::Activation, "activation", mark("Layers multiply and add; a small bend between them makes them powerful."), mark("Without the bends, many layers act like…"), mark("One layer"), mark("A bigger brain")),
    q(L_AGENT, Anim::Gate, "reward", mark("It looks, acts, and learns from rewards."), mark("What teaches it?"), mark("Rewards"), mark("Labels on pictures")),
    q(L_TS_PIECES, Anim::Tokens, "forecast", mark("A long row of numbers is cut into short pieces, like words."), mark("Why cut it?"), mark("Pieces are easier to compare"), mark("To throw some away")),
    q(L_TS_ATTN, Anim::Attention, "attention", mark("The model looks back for moments like this one."), mark("To guess July, what may help most?"), mark("Last July"), mark("Yesterday's news")),
    q(L_TS_PROB, Anim::Sampling, "forecast", mark("An honest forecast gives a range, not one number."), mark("What does a wide band mean?"), mark("The model is unsure"), mark("A big success")),
    q(L_GNN_PASS, Anim::Attention, "graph", mark("Each dot listens to the dots it is linked to."), mark("After two rounds, how far does news travel?"), mark("Two links"), mark("Everywhere")),
    q(L_GNN_AGG, Anim::Pool, "graph", mark("Messages from many neighbours are melted into one."), mark("What comes out of the mixing?"), mark("One new vector per dot"), mark("A new graph")),
    q(L_GNN_SMOOTH, Anim::Curve, "graph", mark("Too many rounds make all dots look the same."), mark("Are more rounds always better?"), mark("No"), mark("Yes")),
    q(L_GEN_NOISE, Anim::Diffusion, "diffusion", mark("The model turns random numbers into a picture."), mark("Same numbers in, what comes out?"), mark("The same picture"), mark("A surprise")),
    q(L_GEN_GROW, Anim::Diffusion, "diffusion", mark("The picture is built up in stages."), mark("Is the picture finished in one go?"), mark("No, stage by stage"), mark("Yes, it is copied")),
    q(L_GEN_WALK, Anim::Embed, "embeddings", mark("Between two starting points lie pictures between two pictures."), mark("Halfway between two points, you find…"), mark("A blend of both"), mark("Nothing")),
    q(L_GEN_EXACT, Anim::Curve, "loss", mark("This kind can say exactly how likely a picture is."), mark("What does it measure?"), mark("How likely a picture is"), mark("How pretty it is")),
    q(L_REC_EMBED, Anim::Embed, "embeddings", mark("Things liked by the same people sit close together."), mark("What puts two films close?"), mark("The same fans"), mark("The same length")),
    q(L_REC_DOT, Anim::Bench, "recommend", mark("Your taste times the item's traits gives a score."), mark("What gets the highest score?"), mark("What fits your taste"), mark("What is newest")),
    q(L_REC_CROSS, Anim::Attention, "recommend", mark("Two facts together can say more than each alone."), mark("What is a cross?"), mark("Two facts combined"), mark("A mistake")),
    q(L_REC_ATTEND, Anim::Attention, "attention", mark("Your last clicks say what you may want next."), mark("What does it read?"), mark("Your history, in order"), mark("Your messages")),
    q(L_SOUND_TOKENS, Anim::Spectrogram, "sound", mark("Sound can be written as rows of whole numbers."), mark("What does the first row hold?"), mark("The rough sound"), mark("The lyrics")),
    q(L_SOUND_DELAY, Anim::Schedule, "next-word", mark("The rough sound is written first, the details a step later."), mark("Why wait with the details?"), mark("They build on the rough part"), mark("To save space")),
    q(L_SOUND_GUIDE, Anim::Guidance, "guided", mark("The model compares itself with and without your words."), mark("What does stronger guidance do?"), mark("Follows your words more"), mark("Plays louder")),
    q(L_VOICE, Anim::Spectrogram, "speech", mark("The text says what to speak, another list of numbers says who speaks."), mark("Swap that list and you get…"), mark("Another voice"), mark("Another text")),
    q(L_BOTTLE, Anim::Bottleneck, "sound", mark("Squeeze the data through a narrow gap and only what matters fits."), mark("What is lost in the squeeze?"), mark("Mostly noise"), mark("Everything")),
    q(L_OPS, Anim::Bench, "layers", mark("A network is a long list of simple steps."), mark("What is one operator?"), mark("One simple step"), mark("A person")),
    q(L_NORM, Anim::Norm, "layers", mark("Numbers are brought back to a common size between steps."), mark("Why rescale?"), mark("To keep training steady"), mark("To shrink the file")),
    q(L_POOL, Anim::Pool, "cnn", mark("Each small square keeps only its strongest number."), mark("What happens to the picture's size?"), mark("It shrinks"), mark("It grows")),
    q(L_CTRL, Anim::Gate, "layers", mark("Some steps decide what runs next while the model works."), mark("What does a Loop step do?"), mark("Repeats a part"), mark("Deletes a part")),
    q(L_3D, Anim::Kernel, "filters", mark("The window slides through time too, so it sees movement."), mark("What suits 3-D filters?"), mark("Video"), mark("A table of prices")),
    q(L_MASK, Anim::Tokens, "pretrain", mark("One word is hidden and the model guesses it."), mark("Which words does it use?"), mark("Those on both sides"), mark("Only those before")),
    q(L_SENT, Anim::Pool, "embeddings", mark("A whole sentence becomes one list of numbers."), mark("What is it good for?"), mark("Finding similar sentences"), mark("Fixing grammar")),
    q(L_TOWERS, Anim::Embed, "embeddings", mark("One network reads pictures, another reads text, both onto one map."), mark("Where does a photo of a dog land?"), mark("Near the word dog"), mark("On a separate map")),
    q(L_CONTRAST, Anim::Train, "embeddings", mark("True pairs are pulled together, wrong pairs pushed apart."), mark("Which pair is pulled together?"), mark("A photo and its caption"), mark("Any two photos")),
    q(L_ZERO, Anim::Softmax, "embeddings", mark("Write the labels as sentences and see which fits the picture best."), mark("Does a new label need new training?"), mark("No"), mark("Yes")),
    q(L_STATE, Anim::Recurrent, "context", mark("It keeps a summary of fixed size instead of every word."), mark("The text gets longer. The memory…"), mark("Stays the same size"), mark("Grows with it")),
    q(L_SELECT, Anim::Gate, "context", mark("Each word decides how much of the past to keep."), mark("Is everything kept?"), mark("No, it chooses"), mark("Yes")),
    q(L_SD_LATENT, Anim::Bottleneck, "diffusion", mark("The work happens on a small, squeezed version of the picture."), mark("Why work small?"), mark("It is much faster"), mark("Screens are small")),
    q(L_SD_SCHEDULE, Anim::Schedule, "diffusion", mark("A plan says how much noise is left at each step."), mark("At the last step the noise is…"), mark("Almost gone"), mark("Greatest")),
    q(L_SD_STEP, Anim::Diffusion, "diffusion", mark("Guess the noise, take some of it away, repeat."), mark("What does the network guess?"), mark("The noise"), mark("The price")),
    q(L_SD_UNET, Anim::UShape, "cnn", mark("First it shrinks the picture to see the whole, then grows it back."), mark("What do the bridges carry across?"), mark("Fine details"), mark("Your prompt")),
    q(L_SD_CROSS, Anim::CrossAttention, "attention", mark("Each part of the picture looks up the words of your prompt."), mark("What do the bright spots show?"), mark("Where a word mattered"), mark("Where the lamp is")),
    q(L_SD_CFG, Anim::Guidance, "guided", mark("The model compares itself with and without your words."), mark("What does stronger guidance do?"), mark("Follows your words more"), mark("Makes it brighter")),
    q(L_SD_SAMPLERS, Anim::Schedule, "diffusion", mark("There are several ways to walk from noise to picture."), mark("What does a sampler choose?"), mark("How each step is taken"), mark("The colours")),
    q(L_FLOW_LATENT, Anim::Bottleneck, "diffusion", mark("The work happens on a small, squeezed version of the picture."), mark("More channels keep…"), mark("More detail"), mark("Less colour")),
    q(L_FLOW_RECT, Anim::Curve, "diffusion", mark("Noise and picture are joined by a straight road."), mark("Why a straight road?"), mark("Fewer steps are enough"), mark("It looks nicer")),
    q(L_FLOW_JOINT, Anim::CrossAttention, "attention", mark("Words and picture pieces look at each other in one place."), mark("Who can look at whom?"), mark("Both at each other"), mark("Only words at words")),
    q(L_FLOW_PACK, Anim::Patches, "pixels", mark("Four neighbouring points are packed into one token with a place."), mark("Why keep the place?"), mark("To put pieces back right"), mark("To count them")),
    q(L_FLOW_GUIDE, Anim::Guidance, "guided", mark("Some models compare twice per step, others learned to need one pass."), mark("One pass instead of two is…"), mark("About twice as fast"), mark("Always better")),
    q(L_FLOW_SHIFT, Anim::Schedule, "diffusion", mark("You can spend more steps early or late."), mark("Early steps decide…"), mark("The rough layout"), mark("The last details")),
    q(L_VLM_PATCHES, Anim::Patches, "pixels", mark("The picture is cut into squares, and each becomes a token."), mark("A larger picture gives…"), mark("More tokens"), mark("Fewer tokens")),
    q(L_VLM_CONNECTOR, Anim::Lens, "embeddings", mark("An adapter makes picture pieces look like words."), mark("What does the connector join?"), mark("Eyes and language"), mark("Two cables")),
    q(L_VLM_SHARE, Anim::Attention, "attention", mark("While answering, the model divides its attention between picture and text."), mark("What does a tall bar mean?"), mark("It looked at the picture a lot"), mark("The picture is tall")),
    q(L_VLM_LOOKED, Anim::Lens, "attention", mark("You can see where the model looked for each word."), mark("Where should “dog” look?"), mark("At the dog"), mark("At the sky")),
];

/// Every lesson opens with its plain sentence and ends with its question.
pub(super) fn with_checks(mut lessons: Vec<Lesson>) -> Vec<Lesson> {
    for l in &mut lessons {
        if let Some(q) = of(l.title) {
            l.scenes.insert(0, scene(Pic::Glyph(q.anim), tr(q.plain)));
            l.scenes.push(scene(Pic::Check, tr(q.ask)));
        }
    }
    lessons
}

/// Where a glossary term is taught from zero: (terms, lesson of "Start here", idea behind it).
const TERMS: &[(&[&str], &str, &str)] = &[
    (&["token", "tokenizer", "vocabulary", "bpe", "sentencepiece", "special_token"], "tokens", ""),
    (&["chat_template", "fine_tuning"], "finetuning", "gradient-descent"),
    (&["context_window", "kv_cache", "sliding_window"], "context", "attention"),
    (&["embedding", "embedding_table", "tied_embeddings", "hidden_size", "latent"], "embeddings", "vectors"),
    (&["cosine_similarity", "clip"], "embeddings", "distance-similarity"),
    (&["transformer", "layer", "residual_stream", "residual_connection", "encoder", "decoder", "encoder_decoder"], "block", "matrix-multiply"),
    (&["attention", "self_attention", "query", "key", "value", "causal_mask", "attention_pattern", "flash_attention", "cross_attention"], "attention", "attention"),
    (&["attention_head", "multi_head_attention", "grouped_query_attention", "multi_query_attention", "induction_head", "attention_sink"], "heads", "attention"),
    (&["layer_norm", "rmsnorm", "pre_norm", "batch_norm"], "block", "normalisation"),
    (&["positional_encoding", "rope", "rope_theta", "absolute_position"], "next-word", "fourier-waves"),
    (&["mlp", "swiglu", "dense_layer", "moe", "expert", "router", "matmul", "tensor"], "layers", "matrix-multiply"),
    (&["gelu", "relu", "silu", "activation_function"], "activations", "activation"),
    (&["neuron", "feature", "superposition"], "neuron", "dot-product"),
    (&["logit", "softmax", "lm_head", "probability_distribution", "top_k_routing"], "next-word", "softmax"),
    (&["greedy", "sampling", "temperature", "top_k", "top_p", "min_p", "beam_search", "repetition_penalty"], "temperature", "sampling"),
    (&["perplexity", "cross_entropy", "kl_divergence", "entropy"], "loss", "entropy"),
    (&["mmlu", "benchmark"], "benchmarks", "hypothesis-test"),
    (&["parameter", "weight"], "parameters", "numbers"),
    (&["quantisation", "q4_k", "q8_0", "bf16", "fp16", "int8"], "quantising", "rounding"),
    (&["gguf", "safetensors"], "formats", ""),
    (&["mel_spectrogram"], "speech", "fourier-waves"),
    (&["patch", "vit"], "pixels", "attention"),
    (&["convolution", "kernel", "feature_map", "stride", "channel"], "filters", "convolution"),
    (&["pooling", "receptive_field", "unet", "skip_connection"], "cnn", "convolution"),
    (&["recurrence", "hidden_state", "lstm", "gru", "gate", "cell_state", "bidirectional"], "next-word", "recurrence"),
    (&["diffusion", "noise_level", "noise_schedule", "epsilon_prediction", "v_prediction", "sampler", "ddim", "euler", "dpm_solver", "lcm", "inpainting"], "diffusion", "distributions"),
    (&["cfg"], "guided", "vectors"),
    (&["lora"], "finetuning", "eigen-svd"),
    (&["gradient_descent"], "descent", "gradient-descent"),
    (&["backpropagation"], "backprop", "chain-rule"),
];

/// The lesson and the idea (may be empty) behind a glossary term.
pub(crate) fn teaches(term: &str) -> Option<(&'static str, &'static str)> {
    TERMS.iter().find(|t| t.0.contains(&term)).map(|t| (t.1, t.2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_and_links_are_valid() {
        let mut titles = std::collections::HashSet::new();
        for q in CHECKS {
            assert!(titles.insert(q.title), "{} twice", q.title);
            assert!(crate::views::course::find(q.learn).is_some(), "{}: no lesson {}", q.title, q.learn);
            assert!(q.right != q.wrong);
        }
        let mut seen = std::collections::HashSet::new();
        for (terms, lesson, idea) in TERMS {
            assert!(crate::views::course::find(lesson).is_some(), "no lesson {lesson}");
            assert!(idea.is_empty() || crate::foundations::IDS.contains(idea), "no idea {idea}");
            for t in *terms {
                assert!(crate::glossary::get(t).is_some(), "no term {t}");
                assert!(seen.insert(t), "{t} twice");
            }
        }
    }

    /// Every lesson title of the Tutorial has its question.
    #[test]
    fn every_lesson_has_a_check() {
        let src = include_str!("facts.rs");
        for l in src.lines().filter(|l| l.starts_with("pub(super) const L_")) {
            let title = l.split('"').nth(1).unwrap();
            assert!(of(title).is_some(), "no question for {title}");
        }
    }
}
