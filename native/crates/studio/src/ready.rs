//! The ready catalogue: Hugging Face models ModelDive can run, by what one wants to do. Every row
//! was opened by our own reader from the Hub (`scripts/check_ready_models.py`), and its size is
//! what "Download" fetches. This is the one list: the browser, Home and the assistant use it.

use modeldive_core::Json;

use crate::ModelKind;
use crate::lang::mark;
use crate::shell::icons::Icon;
use crate::workspace::Target;

/// What Hugging Face's own service answers for a model (besides chat, which is asked live).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hosted {
    Classify,
    Tag,
    Fill,
    Translate,
    Summarise,
}

#[derive(Debug, Clone, Copy)]
pub struct Entry {
    pub repo: &'static str,
    /// The model's own name (not translated).
    pub name: &'static str,
    pub what: &'static str,
    /// Bytes of the files that are opened or downloaded.
    pub bytes: u64,
    pub licence: &'static str,
    pub gated: bool,
    pub hosted: Option<Hosted>,
}

const fn e(repo: &'static str, name: &'static str, what: &'static str, bytes: u64, licence: &'static str, gated: bool, hosted: Option<Hosted>) -> Entry {
    Entry { repo, name, what, bytes, licence, gated, hosted }
}

pub const SHELVES: &[(&str, &[Entry])] = &[
//ROWS
    (mark("Chat"), &[
        e("HuggingFaceTB/SmolLM2-135M-Instruct", "SmolLM2 135M", mark("The smallest one here that can hold a conversation. Quick on any computer."), 272503171, "apache-2.0", false, None),
        e("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2 360M", mark("Small and quick, with better answers than its little sister."), 727118450, "apache-2.0", false, None),
        e("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5 0.5B", mark("A good first choice: small, quick, and it knows many languages."), 999591264, "apache-2.0", false, None),
        e("Qwen/Qwen3-0.6B", "Qwen3 0.6B", mark("Can think step by step before it answers."), 1519196330, "apache-2.0", false, None),
        e("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5 1.5B", mark("Clearly better answers, still light enough for most laptops."), 3098960585, "apache-2.0", false, None),
        e("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek R1 Distill 1.5B", mark("Writes out its reasoning, then the answer. Good for sums and puzzles."), 3561266206, "mit", false, None),
        e("microsoft/Phi-3-mini-4k-instruct", "Phi-3 mini", mark("Strong answers for its size. Needs a computer with plenty of memory."), 7644672810, "mit", false, None),
    ]),
    (mark("Write code"), &[
        e("Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen2.5 Coder 0.5B", mark("Writes and explains short programs. Quick on any computer."), 999591371, "apache-2.0", false, None),
        e("Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen2.5 Coder 1.5B", mark("Writes better programs, still light enough for most laptops."), 3098960926, "apache-2.0", false, None),
    ]),
    (mark("Translate"), &[
        e("Helsinki-NLP/opus-mt-en-ar", "Opus English → Arabic", mark("Translates English into Arabic."), 311415748, "apache-2.0", false, Some(Hosted::Translate)),
        e("Helsinki-NLP/opus-mt-ar-en", "Opus Arabic → English", mark("Translates Arabic into English."), 311493728, "apache-2.0", false, Some(Hosted::Translate)),
        e("Helsinki-NLP/opus-mt-en-fr", "Opus English → French", mark("Translates English into French."), 303750603, "apache-2.0", false, Some(Hosted::Translate)),
        e("Helsinki-NLP/opus-mt-en-es", "Opus English → Spanish", mark("Translates English into Spanish."), 315310424, "apache-2.0", false, Some(Hosted::Translate)),
        e("Helsinki-NLP/opus-mt-en-de", "Opus English → German", mark("Translates English into German."), 300771757, "cc-by-4.0", false, Some(Hosted::Translate)),
        e("Helsinki-NLP/opus-mt-en-zh", "Opus English → Chinese", mark("Translates English into Chinese."), 315321723, "apache-2.0", false, Some(Hosted::Translate)),
        e("Helsinki-NLP/opus-mt-en-ru", "Opus English → Russian", mark("Translates English into Russian."), 311479440, "apache-2.0", false, Some(Hosted::Translate)),
        e("facebook/nllb-200-distilled-600M", "NLLB-200", mark("One model for 200 languages, in any direction."), 2482653971, "cc-by-nc-4.0", false, None),
    ]),
    (mark("Shorten a text"), &[
        e("sshleifer/distilbart-cnn-12-6", "DistilBART", mark("Turns a news article into a few sentences."), 1223676042, "apache-2.0", false, Some(Hosted::Summarise)),
        e("facebook/bart-large-cnn", "BART large", mark("Turns a news article into a few sentences, more carefully but slower."), 1627941444, "mit", false, Some(Hosted::Summarise)),
        e("google/flan-t5-small", "Flan-T5 small", mark("Follows short instructions: summarise, translate, answer."), 311099876, "apache-2.0", false, None),
        e("google/flan-t5-base", "Flan-T5 base", mark("Follows short instructions, with better results than the small one."), 993580447, "apache-2.0", false, None),
    ]),
    (mark("Understand a text"), &[
        e("distilbert/distilbert-base-uncased-finetuned-sst-2-english", "DistilBERT sentiment", mark("Says whether an English sentence sounds positive or negative."), 269020384, "apache-2.0", false, Some(Hosted::Classify)),
        e("cardiffnlp/twitter-roberta-base-sentiment-latest", "RoBERTa sentiment", mark("Positive, neutral or negative? Trained on short posts."), 502406167, "cc-by-4.0", false, Some(Hosted::Classify)),
        e("CAMeL-Lab/bert-base-arabic-camelbert-msa-sentiment", "CAMeLBERT sentiment", mark("Says whether an Arabic sentence sounds positive or negative."), 436699532, "apache-2.0", false, None),
        e("j-hartmann/emotion-english-distilroberta-base", "Emotion", mark("Names the emotion in an English sentence: joy, anger, fear…"), 331163896, "", false, Some(Hosted::Classify)),
        e("papluca/xlm-roberta-base-language-detection", "Language detector", mark("Says which language a text is written in."), 1126424328, "mit", false, Some(Hosted::Classify)),
        e("dslim/bert-base-NER", "BERT names", mark("Finds the people, places and organisations in a text."), 434398179, "mit", false, Some(Hosted::Tag)),
        e("google-bert/bert-base-uncased", "BERT", mark("The famous one: guesses the missing word in a sentence."), 441159090, "apache-2.0", false, Some(Hosted::Fill)),
        e("FacebookAI/xlm-roberta-base", "XLM-RoBERTa", mark("Guesses the missing word, in about 100 languages."), 1129739299, "mit", false, Some(Hosted::Fill)),
    ]),
    (mark("Search by meaning"), &[
        e("sentence-transformers/all-MiniLM-L6-v2", "MiniLM", mark("Turns sentences into numbers, so ones that mean the same end up close together."), 91617680, "apache-2.0", false, None),
        e("BAAI/bge-small-en-v1.5", "BGE small", mark("Made for search: finds the text that answers a question."), 134505940, "mit", false, None),
        e("intfloat/multilingual-e5-small", "E5 multilingual", mark("Compares meanings across about 100 languages."), 515459559, "mit", false, None),
        e("cross-encoder/ms-marco-MiniLM-L6-v2", "MiniLM reranker", mark("Puts search results in order, best answer first."), 91819431, "apache-2.0", false, None),
    ]),
    (mark("Recognise a picture"), &[
        e("microsoft/resnet-18", "ResNet-18", mark("The classic: says what is in a photo, and you can watch every layer."), 46884396, "apache-2.0", false, None),
        e("microsoft/resnet-50", "ResNet-50", mark("A deeper classic, more often right."), 102555318, "apache-2.0", false, None),
        e("timm/mobilenetv3_small_100.lamb_in1k", "MobileNetV3", mark("Built for phones: very small and very quick."), 10246897, "apache-2.0", false, None),
        e("timm/efficientnet_b0.ra_in1k", "EfficientNet-B0", mark("Accurate for its small size."), 21360641, "apache-2.0", false, None),
        e("facebook/convnextv2-atto-1k-224", "ConvNeXt V2 atto", mark("A modern design, in its smallest size."), 14923485, "apache-2.0", false, None),
        e("google/vit-base-patch16-224", "ViT base", mark("Reads a photo as a row of tiles, the way a chat model reads words."), 346369365, "apache-2.0", false, None),
        e("WinKawaks/vit-tiny-patch16-224", "ViT tiny", mark("The same idea in a very small size."), 22963036, "apache-2.0", false, None),
        e("microsoft/swin-tiny-patch4-window7-224", "Swin tiny", mark("Looks at small windows first, then at the whole photo."), 113488520, "apache-2.0", false, None),
        e("facebook/dinov2-small", "DINOv2 small", mark("Learned to see without labels. Shows which parts of a photo belong together."), 88253976, "apache-2.0", false, None),
    ]),
    (mark("Match pictures and words"), &[
        e("openai/clip-vit-base-patch32", "CLIP", mark("Scores how well any words you type describe a photo."), 608871522, "", false, None),
        e("google/siglip-base-patch16-224", "SigLIP", mark("Google’s newer take on CLIP."), 815876043, "apache-2.0", false, None),
    ]),
    (mark("Ask about a picture"), &[
        e("HuggingFaceTB/SmolVLM-256M-Instruct", "SmolVLM 256M", mark("Answers questions about a photo. The smallest of its kind."), 517903220, "apache-2.0", false, None),
        e("HuggingFaceTB/SmolVLM-500M-Instruct", "SmolVLM 500M", mark("Answers questions about a photo, with more detail."), 1019893748, "apache-2.0", false, None),
        e("Qwen/Qwen2-VL-2B-Instruct", "Qwen2-VL 2B", mark("Reads photos, signs and documents. Needs plenty of memory."), 4429610078, "apache-2.0", false, None),
    ]),
    (mark("Make a picture"), &[
        e("segmind/tiny-sd", "Tiny SD", mark("Draws a picture from your words. The lightest one here."), 1062110176, "creativeml-openrail-m", false, None),
        e("nota-ai/bk-sdm-small", "BK-SDM small", mark("A lighter Stable Diffusion that still draws well."), 3973933029, "creativeml-openrail-m", false, None),
        e("stabilityai/sd-turbo", "SD Turbo", mark("Draws in one to four steps, so it is quick."), 10376135475, "", false, None),
        e("stable-diffusion-v1-5/stable-diffusion-v1-5", "Stable Diffusion 1.5", mark("The one that made it famous. Needs plenty of memory and some patience."), 13185992820, "creativeml-openrail-m", false, None),
    ]),
    (mark("Turn speech into text"), &[
        e("openai/whisper-tiny", "Whisper tiny", mark("Writes down what is said, in about 100 languages. Quick."), 155454211, "apache-2.0", false, None),
        e("openai/whisper-base", "Whisper base", mark("Fewer mistakes than tiny, still quick."), 294796559, "apache-2.0", false, None),
        e("openai/whisper-small", "Whisper small", mark("A good balance of quality and speed."), 971388090, "apache-2.0", false, None),
        e("facebook/wav2vec2-base-960h", "wav2vec 2.0", mark("English only. Shows which moment of the sound became which letter."), 377614784, "apache-2.0", false, None),
    ]),
    (mark("Recognise a sound"), &[
        e("MIT/ast-finetuned-audioset-10-10-0.4593", "Audio Spectrogram Transformer", mark("Names what it hears: a dog, rain, a guitar…"), 346433173, "bsd-3-clause", false, None),
        e("superb/hubert-base-superb-er", "HuBERT emotion", mark("Guesses the emotion in a voice."), 378365639, "apache-2.0", false, None),
        e("laion/clap-htsat-unfused", "CLAP", mark("Scores how well any words you type describe a sound."), 617900277, "apache-2.0", false, None),
    ]),
    (mark("Read text aloud"), &[
        e("facebook/mms-tts-eng", "MMS English", mark("Speaks English."), 145233902, "cc-by-nc-4.0", false, None),
        e("facebook/mms-tts-ara", "MMS Arabic", mark("Speaks Arabic. It needs the vowel marks to sound right."), 145234692, "cc-by-nc-4.0", false, None),
        e("facebook/mms-tts-fra", "MMS French", mark("Speaks French."), 145238565, "cc-by-nc-4.0", false, None),
        e("facebook/mms-tts-spa", "MMS Spanish", mark("Speaks Spanish."), 145239338, "cc-by-nc-4.0", false, None),
        e("facebook/mms-tts-deu", "MMS German", mark("Speaks German."), 145239364, "cc-by-nc-4.0", false, None),
        e("facebook/mms-tts-hin", "MMS Hindi", mark("Speaks Hindi."), 145260506, "cc-by-nc-4.0", false, None),
        e("microsoft/speecht5_tts", "SpeechT5", mark("Speaks English in a voice you choose."), 585729129, "mit", false, None),
    ]),
    (mark("Make music"), &[
        e("facebook/musicgen-small", "MusicGen small", mark("Describe a tune and it plays one."), 2367666280, "cc-by-nc-4.0", false, None),
    ]),
    (mark("Predict the future"), &[
        e("amazon/chronos-bolt-tiny", "Chronos-Bolt tiny", mark("Continues any series of numbers: sales, weather, visits. Very quick."), 34632077, "apache-2.0", false, None),
        e("amazon/chronos-bolt-small", "Chronos-Bolt small", mark("The same, more accurate."), 190898554, "apache-2.0", false, None),
        e("amazon/chronos-t5-tiny", "Chronos T5 tiny", mark("Draws many possible futures instead of one."), 33595845, "apache-2.0", false, None),
    ]),
    (mark("Predict from a table"), &[
        e("julien-c/wine-quality", "Wine quality", mark("Rates a wine from its chemistry, with a scikit-learn model."), 189515, "", false, None),
        e("scikit-learn/tabular-playground", "Decision tree", mark("Follows yes-or-no questions down to an answer."), 65873, "", false, None),
        e("julien-c/skops-digits", "Handwritten digits", mark("Reads a small handwritten digit, with a scikit-learn model."), 204418, "", false, None),
    ]),
    (mark("Proteins and DNA"), &[
        e("facebook/esm2_t6_8M_UR50D", "ESM-2 8M", mark("Reads a protein as a sentence of amino acids. Very small."), 31387085, "mit", false, None),
        e("facebook/esm2_t12_35M_UR50D", "ESM-2 35M", mark("The same, and it knows more about how proteins fold."), 136011594, "mit", false, Some(Hosted::Fill)),
        e("InstaDeepAI/nucleotide-transformer-v2-50m-multi-species", "Nucleotide Transformer", mark("Reads DNA from hundreds of species."), 223679698, "cc-by-nc-sa-4.0", false, None),
        e("zhihan1996/DNA_bert_6", "DNABERT", mark("Reads DNA six letters at a time."), 359230236, "", false, None),
    ]),
    (mark("Play a game"), &[
        e("sb3/ppo-CartPole-v1", "CartPole", mark("Learned by trial and error to balance a pole on a cart."), 129116, "", false, None),
        e("sb3/ppo-LunarLander-v2", "Lunar Lander", mark("Learned to land a spacecraft softly."), 131847, "", false, None),
        e("sb3/ppo-MountainCar-v0", "Mountain Car", mark("Learned to swing a weak car up a hill."), 121508, "", false, None),
        e("sb3/sac-Pendulum-v1", "Pendulum", mark("Learned to hold a pendulum upright."), 2988607, "", false, None),
    ]),
    (mark("Other ways to build a language model"), &[
        e("openai-community/gpt2", "GPT-2", mark("The one that started it. Continues any text you begin."), 554331411, "mit", false, None),
        e("roneneldan/TinyStories-33M", "TinyStories", mark("Knows only children’s stories, and tells them well."), 294219526, "", false, None),
        e("state-spaces/mamba-130m-hf", "Mamba 130M", mark("No attention at all: it keeps a running memory instead."), 518689579, "", false, None),
        e("RWKV/rwkv-4-169m-pile", "RWKV 169M", mark("Reads one word at a time, like the older recurrent networks."), 679560819, "", false, None),
        e("ibm-granite/granite-3.1-1b-a400m-instruct", "Granite 3.1 MoE", mark("A team of experts: only a few of them work on each word."), 2674008049, "apache-2.0", false, None),
    ]),
//END
];

pub fn entries() -> impl Iterator<Item = (&'static str, &'static Entry)> {
    SHELVES.iter().flat_map(|(p, list)| list.iter().map(move |e| (*p, e)))
}

pub fn find(repo: &str) -> Option<&'static Entry> {
    entries().map(|(_, e)| e).find(|e| e.repo.eq_ignore_ascii_case(repo))
}

pub fn icon(purpose: &str) -> Icon {
    match purpose {
        "Chat" => Icon::Chat,
        "Write code" => Icon::Pencil,
        "Translate" => Icon::Exchange,
        "Shorten a text" => Icon::Paper,
        "Understand a text" => Icon::Tokens,
        "Search by meaning" => Icon::Search,
        "Recognise a picture" => Icon::Eye,
        "Match pictures and words" => Icon::Link,
        "Ask about a picture" => Icon::Lens,
        "Make a picture" => Icon::Sparkle,
        "Turn speech into text" => Icon::Waveform,
        "Recognise a sound" => Icon::Pulse,
        "Read text aloud" => Icon::Speaker,
        "Make music" => Icon::BellCurve,
        "Predict the future" => Icon::Trend,
        "Predict from a table" => Icon::Bars,
        "Proteins and DNA" => Icon::Dna,
        "Play a game" => Icon::Robot,
        _ => Icon::Branch,
    }
}

/// Entries whose name, sentence, repository or purpose holds every word of `query`, in English
/// or in the language on screen.
pub fn search(query: &str) -> Vec<(&'static str, &'static Entry)> {
    let words: Vec<String> = query.to_lowercase().split_whitespace().map(str::to_string).collect();
    entries()
        .filter(|(p, e)| {
            let hay = format!("{} {} {} {} {} {}", e.repo, e.name, e.what, p, crate::lang::tr(e.what), crate::lang::tr(p)).to_lowercase();
            words.iter().all(|w| hay.contains(w.as_str()))
        })
        .collect()
}

/// The page that suits a model once it is open, with an example ready in it. Pages that write or
/// work something out quickly start by themselves; drawing a picture waits for a click.
pub fn landing(kind: ModelKind, purpose: Option<&str>, repo: &str) -> Target {
    let mut t = Target::new();
    let mut go = |view: &str, action: Option<(&str, &str, &str)>| {
        t.view = view.to_string();
        t.action = action.map(|(name, key, value)| {
            let mut args = Json::object();
            if !key.is_empty() {
                args.insert(key, value);
            }
            (name.to_string(), args)
        });
    };
    match kind {
        ModelKind::TextGeneration => match purpose {
            Some("Write code") => go("Chat", Some(("send", "text", "Write a Python function that reverses a string."))),
            Some("Ask about a picture") => go("Chat", None),
            _ => go("Chat", Some(("send", "text", "Why is the sky blue? Answer in two sentences."))),
        },
        ModelKind::Translation => go("Text to text", Some(("run", "prompt", if purpose == Some("Shorten a text") { ARTICLE } else if repo.contains("-ar-en") { "الشمس مشرقة اليوم." } else { "The sun is shining today." }))),
        ModelKind::Encoder => match purpose {
            Some("Proteins and DNA") => go("Encode", None),
            Some("Understand a text") if repo.contains("arabic") => go("Encode", Some(("run", "prompt", "هذا الكتاب رائع."))),
            Some("Understand a text") if repo.contains("NER") => go("Encode", Some(("run", "prompt", "Marie Curie worked in Paris."))),
            Some("Understand a text") if repo.contains("sentiment") || repo.contains("emotion") || repo.contains("sst-2") => go("Encode", Some(("run", "prompt", "I loved every minute of this film."))),
            _ => go("Encode", None),
        },
        ModelKind::SpeechToText => go("Listen", None),
        ModelKind::VisionEncoder => go("See", None),
        ModelKind::Network(_) => go("Live network", Some(("run", "", ""))),
        ModelKind::TextToSpeech if purpose == Some("Make music") => go("Speak", None),
        ModelKind::TextToSpeech if repo.ends_with("-eng") || repo.contains("speecht5") => go("Speak", Some(("speak", "text", "Hello! I am a small model, and I can read this aloud."))),
        ModelKind::TextToSpeech => go("Speak", None),
        ModelKind::ImageGeneration | ModelKind::Generative => go("Generate", None),
        ModelKind::Forecaster => go("Forecast", Some(("forecast", "", ""))),
        ModelKind::Gnn => go("Graph", None),
        ModelKind::Recommender => go("Recommend", None),
        ModelKind::Policy => go("Live", None),
        ModelKind::Unknown => go("Overview", None),
    }
    t
}

const ARTICLE: &str = "The city opened a new bridge on Monday after four years of work. It links the old harbour to the railway station and is reserved for people on foot and on bicycles. The mayor said that about nine thousand people a day are expected to use it, and that the trip between the two districts now takes six minutes instead of twenty. Two of the older ferries will stop running in the spring.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_is_sound() {
        let mut seen = std::collections::HashSet::new();
        for (p, list) in SHELVES {
            assert!(!list.is_empty(), "{p} is empty");
        }
        for (p, e) in entries() {
            assert!(modeldive_core::remote::hub::parse(e.repo).is_some(), "{} is not a repository", e.repo);
            assert!(seen.insert(e.repo), "{} is listed twice", e.repo);
            assert!(e.bytes > 1000 && !e.name.is_empty() && e.what.ends_with(['.', '…', '!']), "{p}: {}", e.repo);
        }
        assert!(seen.len() >= 60);
    }

    #[test]
    fn search_reads_names_and_purposes() {
        assert!(search("whisper").iter().any(|(_, e)| e.repo == "openai/whisper-tiny"));
        assert!(search("read text aloud").len() >= 3);
        assert!(search("no such words here").is_empty());
    }

    #[test]
    fn every_landing_is_a_page_that_has_the_action() {
        let studio = crate::Studio::new(None);
        let infos = studio.view_infos();
        use ModelKind::*;
        for kind in [TextGeneration, Translation, SpeechToText, Encoder, VisionEncoder, Network(modeldive_engine::graph::Family::Mlp), TextToSpeech, ImageGeneration, Policy, Forecaster, Gnn, Generative, Recommender, Unknown] {
            for (p, _) in SHELVES {
                for repo in ["a/b", "a/opus-mt-ar-en", "a/mms-tts-eng", "a/x-sentiment"] {
                    let t = landing(kind, Some(p), repo);
                    let v = infos.iter().find(|v| v.name == t.view).unwrap_or_else(|| panic!("no page {}", t.view));
                    assert!(v.kinds.is_empty() || !t.view.is_empty());
                    if let Some((a, _)) = &t.action {
                        assert!(v.actions.iter().any(|s| s.name == a.as_str()), "{} has no action {a}", t.view);
                    }
                }
            }
        }
    }
}
