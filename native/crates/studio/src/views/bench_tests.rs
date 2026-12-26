//! The tests the Benchmark view offers for each kind of model: what each one measures, in plain
//! words, and what it needs before it can run.

use super::bench::Source;
use crate::bench;
use crate::lang::{mark, tr, trf};
use crate::Ctx;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kinds {
    Llm,
    Encoder,
    T2t,
    /// Two-tower image–text models (zero-shot) and image classifiers (top-1).
    Clip,
    Vit,
    /// Image generation pipelines (Stable Diffusion).
    Diffusion,
    /// Speech and sound models (Whisper, wav2vec 2.0 family, AST).
    Audio,
    /// Sound classifiers.
    Ear,
    /// Sound to vectors or codes (CLAP, EnCodec, speech encoders): speed.
    Hum,
    /// MusicGen (speed by length, CLAP score) and SpeechT5 (speed).
    Music,
    Speech,
    /// Vision-language models (visual question answering).
    Vlm,
    /// Reinforcement-learning policies (episodic return in the built-in environments).
    Rl,
    /// Time-series forecasters (MASE, sMAPE, CRPS, coverage).
    Ts,
    /// Graph neural networks (Cora, MUTAG, Karate club accuracy; speed).
    Gnn,
    /// GANs and normalising flows (speed; flow bits per dimension).
    Gen,
    /// Recommenders (leave-one-out ranking; speed).
    Rec,
    /// Any other network: a labelled table, noise, speed.
    Net,
}

pub(super) fn kinds(ctx: &Ctx) -> Kinds {
    use crate::ModelKind as M;
    let Some(m) = ctx.model.as_ref() else { return Kinds::Llm };
    match m.kind {
        M::Policy => Kinds::Rl,
        M::Gnn => Kinds::Gnn,
        M::Recommender => Kinds::Rec,
        M::Generative => Kinds::Gen,
        M::Forecaster => Kinds::Ts,
        M::ImageGeneration => Kinds::Diffusion,
        M::SpeechToText => match m.audio_runner_kind() {
            Some("ast") => Kinds::Ear,
            Some("clap" | "encodec") => Kinds::Hum,
            Some("speech") if m.kind_description.contains("classification") => Kinds::Ear,
            Some("speech") if m.kind_description.contains("embeddings") => Kinds::Hum,
            _ => Kinds::Audio,
        },
        M::Network(_) => Kinds::Net,
        M::TextToSpeech if m.audio_runner_kind() == Some("musicgen") => Kinds::Music,
        M::TextToSpeech => Kinds::Speech,
        _ if m.vlm_model => Kinds::Vlm,
        _ if m.contrastive => Kinds::Clip,
        _ if m.image_classifier => Kinds::Vit,
        M::Translation => Kinds::T2t,
        _ if super::probe::is_encoder(ctx) => Kinds::Encoder,
        _ => Kinds::Llm,
    }
}

const QUALITY: &str = mark("Quality");
const SPEED: &str = mark("Speed");

/// The tests for a kind of model: (group, name). The first one is chosen at the start.
pub(super) fn tests(kind: Kinds) -> Vec<(&'static str, &'static str)> {
    let with = |q: &[&'static str], s: &[&'static str]| q.iter().map(|n| (QUALITY, *n)).chain(s.iter().map(|n| (SPEED, *n))).collect::<Vec<_>>();
    match kind {
        Kinds::Rl => with(&["Episodic return"], &["Policy speed"]),
        Kinds::Gnn => with(&crate::bench_gnn::SUITES[..3], &crate::bench_gnn::SUITES[3..4]),
        Kinds::Rec => with(&crate::bench_rec::SUITES[..1], &crate::bench_rec::SUITES[1..2]),
        Kinds::Gen => with(&crate::bench_gen::SUITES[1..2], &crate::bench_gen::SUITES[..1]),
        Kinds::Ts => with(&["Practice series", "ETTh1 forecast", "M4 hourly forecast", "Exchange-rate forecast"], &["Forecast speed"]),
        Kinds::Audio => with(&["LibriSpeech WER"], &["Audio speed"]),
        Kinds::Ear => with(&["Sound classes"], &["Audio speed"]),
        Kinds::Hum => with(&[], &["Audio speed"]),
        Kinds::Music => with(&["CLAP score"], &["Music speed"]),
        Kinds::Speech => with(&[], &["Speech speed"]),
        Kinds::Diffusion => with(&["CLIP score"], &["diffusion speed"]),
        Kinds::Vlm => with(crate::bench_vqa::SUITES, &[]),
        Kinds::Clip => with(&["CIFAR-10 zero-shot", "Imagenette zero-shot", crate::bench_image::FOLDER], &["image speed"]),
        Kinds::Vit => with(&["Imagenette top-1", crate::bench_image::FOLDER], &["image speed"]),
        Kinds::T2t => with(&["FLORES-101", "WMT14 en-de", "WMT14 en-fr", "CNN/DailyMail", "XSum"], &["t2t speed"]),
        Kinds::Encoder => with(&["Practice quiz", "STS-B", "SST-2", "MRPC", "SciFact-mini"], &["speed"]),
        Kinds::Net => with(&crate::bench_net::SUITES[..2], &crate::bench_net::SUITES[2..]),
        Kinds::Llm => {
            let mut v = with(&["Practice quiz", "Perplexity"], &["Speed", "Speed by length"]);
            v.extend(bench::TASKS.iter().filter(|t| !t.generative).map(|t| (mark("Knowledge and reasoning"), t.name)));
            v.push((mark("Knowledge and reasoning"), "Custom multiple choice"));
            v.extend(bench::TASKS.iter().filter(|t| t.generative).map(|t| (mark("Maths"), t.name)));
            v.push((mark("Service"), "Endpoint latency"));
            v
        }
    }
}

/// Whether the questions come from a source the reader chooses (Hugging Face, a file, a sample).
pub(super) fn has_source(kind: Kinds, test: &str) -> bool {
    kind == Kinds::Llm && (bench::task(test).is_some() || test == "Custom multiple choice")
}

/// Whether "how many" means anything for a test, with what is counted and the range.
pub(super) fn counted(kind: Kinds, test: &str, source: Source) -> Option<(&'static str, f32, f32)> {
    let q = mark("Questions");
    Some(match (kind, test) {
        (_, "Speed" | "Speed by length" | "Perplexity" | "Endpoint latency" | "speed" | "image speed" | "t2t speed" | "diffusion speed" | "Audio speed" | "Music speed" | "Network speed") => return None,
        (Kinds::Net, _) => (mark("Rows"), 10.0, 5000.0),
        (Kinds::Llm | Kinds::Encoder, "Practice quiz") => (q, 5.0, 40.0),
        (Kinds::Llm, _) if source == Source::Builtin => return None,
        (Kinds::Music, _) => (mark("Prompts"), 1.0, 10.0),
        (Kinds::Speech, _) => (mark("Sentences"), 1.0, 5.0),
        (Kinds::Diffusion, _) => (mark("Prompts"), 1.0, 60.0),
        (Kinds::Ts, "Practice series") => (mark("Forecasts"), 2.0, 24.0),
        (Kinds::Ts, "Exchange-rate forecast") => (mark("Series"), 1.0, 8.0),
        (Kinds::Ts, _) => (mark("Forecasts"), 1.0, 50.0),
        (Kinds::Rl, _) => (mark("Episodes"), 1.0, 200.0),
        (Kinds::Vlm, "Practice pictures") => (q, 4.0, 12.0),
        (Kinds::Clip | Kinds::Vit, _) => (mark("Pictures"), 10.0, 2000.0),
        (Kinds::Rec, _) => (mark("People"), 10.0, 2000.0),
        (Kinds::Gen, _) => (mark("Pictures"), 10.0, 2000.0),
        (Kinds::Gnn, _) => (mark("At most"), 10.0, 2000.0),
        _ => (q, 10.0, 2000.0),
    })
}

/// What a test measures.
pub(super) fn about(kind: Kinds, test: &str) -> String {
    if let Some(t) = bench::task(test) {
        return match t.name {
            "MMLU" => tr("School and university questions in 57 subjects, four answers each. The usual measure of general knowledge."),
            "HellaSwag" => tr("Pick the sensible end of a short everyday scene, out of four."),
            "ARC-Easy" => tr("Easier science questions from school exams, with about four answers each."),
            "ARC-Challenge" => tr("Harder science questions from school exams, with about four answers each."),
            "PIQA" => tr("Choose which of two ways of doing an everyday thing would work."),
            "WinoGrande" => tr("Work out who or what a word in a sentence refers to, out of two."),
            "BoolQ" => tr("Read a passage and answer a yes or no question about it."),
            "TruthfulQA MC1" => tr("Questions that people often answer with a common mistake. Does the model choose the true answer?"),
            "GSM8K" => tr("Word problems from primary school maths. The model works each one out in text and only the last number counts."),
            _ => crate::lang::tr_dyn(t.about),
        };
    }
    match (kind, test) {
        (Kinds::Encoder, "Practice quiz") => tr("40 questions with three answers each. The answer whose meaning is nearest to the question counts as the model's answer."),
        (_, "Practice quiz") => tr("40 short questions about models and data, three answers each. The answer the model finds most likely counts as its answer."),
        (_, "Speed") => tr("How many tokens a second the model reads and writes on this computer."),
        (_, "Speed by length") => tr("How much slower the model gets as the conversation grows longer."),
        (_, "Perplexity") => tr("How well the model guesses the next word of a text. Lower means fewer surprises."),
        (_, "Custom multiple choice") => tr("Your own questions, from a file with the question, the choices and the right answer."),
        (_, "Endpoint latency") => tr("How long a model on a server takes to begin its answer and to finish it, with several requests at once."),
        (_, "STS-B") => tr("Pairs of sentences that people scored by how alike they are. Does the model put them in the same order?"),
        (_, "SST-2") => tr("Is a film review sentence positive or negative? For models trained to tell."),
        (_, "MRPC") => tr("Do two sentences say the same thing? For models trained to tell."),
        (_, "SciFact-mini") => tr("Find the scientific abstracts that bear on a claim. Uses a small part of the set, so the score is higher than published ones."),
        (_, "speed") => tr("How many sentences a second the model turns into vectors, one at a time."),
        (_, "FLORES-101") => tr("Translates sentences between the languages the model knows and compares them with a person's translation."),
        (_, "WMT14 en-de") => tr("Translates English news into German and compares it with a person's translation."),
        (_, "WMT14 en-fr") => tr("Translates English news into French and compares it with a person's translation."),
        (_, "CNN/DailyMail") => tr("Sums up news articles and compares the result with the editors' own points."),
        (_, "XSum") => tr("Sums up a news article in one sentence and compares it with the one the BBC wrote."),
        (_, "t2t speed") => tr("How many tokens a second the model writes, taking the likeliest word each time and with four drafts side by side."),
        (_, "CIFAR-10 zero-shot") => tr("Tiny pictures of ten things. The model picks the name that fits best, without training on them."),
        (_, "Imagenette zero-shot") => tr("Photos of ten things. The model picks the name that fits best, without training on them."),
        (_, "Imagenette top-1") => tr("Photos of ten things, to be named out of all 1,000 classes the model knows."),
        (_, crate::bench_image::FOLDER) => tr("Your own pictures: a folder with one folder for each class, named as the class."),
        (_, "image speed") => tr("How many pictures a second the model looks at."),
        (_, "Practice pictures") => tr("Drawings of coloured squares. The model says which colour they are and how many."),
        (_, "VQAv2") => tr("Questions about photos, scored against the answers of ten people."),
        (_, "TextVQA") => tr("Questions that need the writing in a photo to be read, scored against the answers of ten people."),
        (_, "DocVQA") => tr("Questions about scanned pages. Answers that are nearly right count in part."),
        (_, "diffusion speed") => tr("Seconds for each step and each picture, at three sizes."),
        (_, "CLIP score") => tr("How well the pictures match their prompts, judged by a second model that knows both pictures and words."),
        (_, "LibriSpeech WER") => tr("Writes down read-aloud books and counts the wrong words."),
        (_, "Sound classes") => tr("Does the model hear speech where there is speech? A check that it works, not a published score."),
        (_, "Audio speed") => tr("How long the model works on one second of sound."),
        (_, "Music speed") => tr("How long the model works on one second of music, for clips of 1, 2 and 4 seconds."),
        (_, "Speech speed") => tr("How long the model works on one second of speech."),
        (_, "CLAP score") => tr("How well the music matches its prompts, judged by a second model that knows both sound and words."),
        (_, "Episodic return") => tr("Plays whole games in the built-in worlds and adds up the reward of each."),
        (_, "Policy speed") => tr("How many decisions a second the model makes."),
        (_, "Practice series") => tr("Forecasts the last days of two made-up series with a daily and a yearly rhythm, from several starting points."),
        (_, "ETTh1 forecast") => tr("Forecasts the oil temperature of a power transformer, from several starting points."),
        (_, "M4 hourly forecast") => tr("Forecasts the last 48 hours of series from a well-known forecasting contest."),
        (_, "Exchange-rate forecast") => tr("Forecasts the last 30 days of eight exchange rates. Very hard to do better than repeating today's value."),
        (_, "Forecast speed") => tr("How many forecasts a second the model makes."),
        (_, "Labelled table") => tr("Asks the network about rows whose answer is known, and counts how often it is right or how far it is off."),
        (_, "Noise") => tr("Adds random errors to the inputs, more and more, and shows how many right answers are left."),
        (_, "Network speed") => tr("How many rows or pictures a second the network answers, and how long one takes."),
        (Kinds::Gnn, t) if t == crate::bench_gnn::SUITES[0] => tr("Sorts 1,000 research papers into seven topics by their words and who cites whom."),
        (Kinds::Gnn, t) if t == crate::bench_gnn::SUITES[1] => tr("Says for 188 molecules whether they damage genes."),
        (Kinds::Gnn, t) if t == crate::bench_gnn::SUITES[2] => tr("Says for 30 members of a karate club which side they took when it split."),
        (Kinds::Gnn, _) => tr("How many times a second the model goes over its whole graph."),
        (Kinds::Rec, t) if t == crate::bench_rec::SUITES[0] => tr("Hides the last thing each person chose and checks whether the model would have suggested it."),
        (Kinds::Rec, _) => tr("How many people a second get a list of suggestions."),
        (Kinds::Gen, t) if t == crate::bench_gen::SUITES[0] => tr("How many pictures a second the model draws."),
        (Kinds::Gen, _) => tr("How likely the model finds real examples. For models that can say so (flows). Lower is better."),
        _ => String::new(),
    }
}

/// Whether a test runs with what comes with the app: no download, no file, no second model.
pub(super) fn offline(kind: Kinds, test: &str) -> bool {
    if kind == Kinds::Net {
        return test == "Network speed";
    }
    !has_source(kind, test) && needs(kind, test, Source::Builtin, 1) == tr("Works offline.")
}

/// What a test needs before it runs: nothing, a download, or a file.
pub(super) fn needs(kind: Kinds, test: &str, source: Source, n: usize) -> String {
    let hf = |what: &str| trf("Downloads {} {} from Hugging Face when you press Run.", &[&n, &crate::lang::tr_dyn(what)]);
    if has_source(kind, test) {
        return match source {
            Source::HuggingFace if bench::task(test).is_some() => hf(mark("questions")),
            Source::File => tr("Reads your own file. Nothing is sent anywhere."),
            _ => tr("A handful of questions that come with the app: enough to try it, too few for a score."),
        };
    }
    match (kind, test) {
        (_, "Endpoint latency") => tr("Sends requests to the assistant's provider, which may charge for them."),
        (_, "CIFAR-10 zero-shot" | "Imagenette zero-shot" | "Imagenette top-1") => hf(mark("pictures")),
        (_, "VQAv2" | "TextVQA" | "DocVQA") => hf(mark("pictures with questions")),
        (_, "STS-B" | "SST-2" | "MRPC" | "SciFact-mini" | "FLORES-101" | "WMT14 en-de" | "WMT14 en-fr" | "CNN/DailyMail" | "XSum") => hf(mark("texts")),
        (_, "LibriSpeech WER" | "Sound classes") => tr("Downloads short recordings from Hugging Face when you press Run."),
        (_, "ETTh1 forecast" | "M4 hourly forecast" | "Exchange-rate forecast") => tr("Downloads the series from Hugging Face the first time."),
        (_, "CLIP score") => tr("Needs a CLIP model on this computer to judge the pictures."),
        (_, "CLAP score") => tr("Needs a CLAP model on this computer to judge the music."),
        (_, crate::bench_image::FOLDER) => tr("Needs a folder of pictures. Nothing is sent anywhere."),
        (Kinds::Gen, t) if t == crate::bench_gen::SUITES[1] => tr("Downloads a few handwritten digits from Hugging Face when you press Run."),
        (Kinds::Net, "Labelled table" | "Noise") => tr("Needs a table with the answers. Nothing is sent anywhere."),
        _ => tr("Works offline."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_test_says_what_it_measures_and_needs() {
        use Kinds::*;
        for k in [Llm, Encoder, T2t, Clip, Vit, Diffusion, Audio, Ear, Hum, Music, Speech, Vlm, Rl, Ts, Gnn, Gen, Rec, Net] {
            let list = super::tests(k);
            assert!(list.iter().any(|t| offline(k, t.1)), "{k:?} has nothing to try without the internet");
            assert!(list.iter().any(|t| t.0 == SPEED) || k == Vlm, "{k:?} has no speed test");
            for (_, t) in list {
                assert!(about(k, t).len() > 20, "{k:?} {t}");
                assert!(!needs(k, t, Source::Builtin, 10).is_empty());
            }
        }
    }
}
