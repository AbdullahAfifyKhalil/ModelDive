//! Visual question answering for vision-language models: VQAv2 and TextVQA scored with the
//! official VQA accuracy (answers normalised as the VQA evaluation script does, then each of the
//! ten human answers left out in turn: min(1, matches among the other nine / 3), averaged), DocVQA
//! with ANLS (1 − normalised Levenshtein distance, 0 below 0.5, best over the references), and
//! speed (encode time, prefill time, tokens per second) measured on every question. Rows come
//! from the Hugging Face datasets-server with retries; when it cannot be reached a small bundled
//! set of generated pictures is used and the run is labelled "not a real score".

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::image::Image;
use modeldive_engine::vlm::Vlm;

use crate::bench::{now_string, Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::{tr, trf};

pub const SUITES: &[&str] = &["Practice pictures", "VQAv2", "TextVQA", "DocVQA"];
/// The prompt suffix LLaVA-style evaluations use for short answers.
pub const SHORT: &str = "Answer the question using a single word or phrase.";
const MAX_NEW: usize = 16;

/// Dataset, config, split (the lmms-lab copies; the old names redirect to these).
fn source(suite: &str) -> (&'static str, &'static str, &'static str) {
    match suite {
        "VQAv2" => ("lmms-lab-encoder/VQAv2", "default", "validation"),
        "TextVQA" => ("lmms-lab-encoder/textvqa", "default", "validation"),
        _ => ("lmms-lab-encoder/DocVQA", "DocVQA", "validation"),
    }
}

// ---------------------------------------------------------------------------------------------
// Answer normalisation (the VQA evaluation script's processPunctuation + processDigitArticle)

const CONTRACTIONS: [(&str, &str); 38] = [
    ("aint", "ain't"), ("arent", "aren't"), ("cant", "can't"), ("couldve", "could've"), ("couldnt", "couldn't"), ("didnt", "didn't"), ("doesnt", "doesn't"), ("dont", "don't"), ("hadnt", "hadn't"), ("hasnt", "hasn't"),
    ("havent", "haven't"), ("hed", "he'd"), ("hes", "he's"), ("howd", "how'd"), ("howll", "how'll"), ("hows", "how's"), ("Im", "I'm"), ("Ive", "I've"), ("isnt", "isn't"), ("itd", "it'd"),
    ("itll", "it'll"), ("let's", "let's"), ("mightve", "might've"), ("mustve", "must've"), ("shouldve", "should've"), ("shouldnt", "shouldn't"), ("thats", "that's"), ("theres", "there's"), ("theyre", "they're"), ("theyve", "they've"),
    ("wasnt", "wasn't"), ("werent", "weren't"), ("whats", "what's"), ("wheres", "where's"), ("whos", "who's"), ("wont", "won't"), ("wouldnt", "wouldn't"), ("youre", "you're"),
];
const NUMBERS: [(&str, &str); 11] = [("none", "0"), ("zero", "0"), ("one", "1"), ("two", "2"), ("three", "3"), ("four", "4"), ("five", "5"), ("six", "6"), ("seven", "7"), ("eight", "8"), ("nine", "9")];
const PUNCT: &[char] = &[';', '/', '[', ']', '"', '{', '}', '(', ')', '=', '+', '\\', '_', '-', '>', '<', '@', '`', ',', '?', '!'];

/// processPunctuation: a mark next to a space (or any text with a digit,digit comma) is
/// removed everywhere, otherwise it becomes a space; a full stop not followed by a digit goes.
fn punctuation(text: &str) -> String {
    let b: Vec<char> = text.chars().collect();
    let comma_digits = b.windows(3).any(|w| w[0].is_ascii_digit() && w[1] == ',' && w[2].is_ascii_digit());
    let mut out = text.to_string();
    for &p in PUNCT {
        let spaced = out.contains(&format!("{p} ")) || out.contains(&format!(" {p}"));
        out = if spaced || comma_digits { out.replace(p, "") } else { out.replace(p, " ") };
    }
    let c: Vec<char> = out.chars().collect();
    c.iter().enumerate().filter(|(i, &ch)| ch != '.' || c.get(i + 1).is_some_and(char::is_ascii_digit)).map(|(_, ch)| *ch).collect()
}

/// processDigitArticle: lower case, number words to digits, no articles, contractions restored.
fn digit_article(text: &str) -> String {
    let lower = text.to_lowercase();
    let words: Vec<String> = lower
        .split_whitespace()
        .map(|w| NUMBERS.iter().find(|(k, _)| *k == w).map_or(w, |(_, v)| v))
        .filter(|w| !matches!(*w, "a" | "an" | "the"))
        .map(|w| CONTRACTIONS.iter().find(|(k, _)| *k == w).map_or(w.to_string(), |(_, v)| v.to_string()))
        .collect();
    words.join(" ")
}

/// Normalise one answer the way the VQA evaluation does.
pub fn normalize(answer: &str) -> String {
    digit_article(&punctuation(answer.replace(['\n', '\t'], " ").trim()))
}

/// The VQA accuracy of one prediction against the human answers (usually ten). As in the VQA
/// script (and lmms-eval), the references are normalised only when they disagree.
pub fn vqa_accuracy(pred: &str, answers: &[String]) -> f64 {
    if answers.is_empty() {
        return 0.0;
    }
    let p = normalize(pred);
    let clean: Vec<String> = answers.iter().map(|a| a.replace(['\n', '\t'], " ").trim().to_string()).collect();
    let differ = clean.iter().any(|a| *a != clean[0]);
    let gts: Vec<String> = if differ { clean.iter().map(|a| normalize(a)).collect() } else { clean };
    let mut total = 0.0;
    for i in 0..gts.len() {
        let matches = gts.iter().enumerate().filter(|(j, g)| *j != i && **g == p).count();
        total += (matches as f64 / 3.0).min(1.0);
    }
    total / gts.len() as f64
}

fn levenshtein(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + (ca != cb) as usize).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// ANLS of one prediction (DocVQA): best 1 − NL over the references, 0 when NL ≥ 0.5.
pub fn anls(pred: &str, answers: &[String]) -> f64 {
    let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    let p: Vec<char> = norm(pred).chars().collect();
    answers
        .iter()
        .map(|a| {
            let g: Vec<char> = norm(a).chars().collect();
            let len = p.len().max(g.len());
            let nl = if len == 0 { 0.0 } else { levenshtein(&p, &g) as f64 / len as f64 };
            if nl < 0.5 { 1.0 - nl } else { 0.0 }
        })
        .fold(0.0, f64::max)
}

// ---------------------------------------------------------------------------------------------
// Questions

struct Question {
    image: Image,
    question: String,
    answers: Vec<String>,
}

/// The reference answers of a row: plain strings, or VQAv2's `{answer, ...}` objects.
fn answers_of(row: &Json) -> Vec<String> {
    let list = row.get("answers").and_then(Json::as_array).unwrap_or(&[]);
    list.iter().filter_map(|a| a.as_str().map(String::from).or_else(|| a.get("answer").and_then(Json::as_str).map(String::from))).collect()
}

/// Rows a few at a time with retries (rows with pictures are large and the server answers 5xx
/// now and then); a page it keeps refusing is skipped.
fn rows(suite: &str, n: usize, p: &Progress) -> Result<Vec<Json>, String> {
    let (dataset, config, split) = source(suite);
    let mut out = Vec::new();
    let mut offset = 0;
    let mut misses = 0;
    while out.len() < n && misses < 4 {
        let url = format!("https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length=5");
        let mut got = None;
        for attempt in 0..5 {
            if p.cancelled() {
                return Err("stopped".into());
            }
            p.set(out.len() as f32 / n.max(1) as f32 * 0.3, trf("Fetching {} rows {}–{}", &[&dataset, &offset, &(offset + 5)]));
            match crate::net::send(&crate::net::Request::get(&url).timeout(90)) {
                Ok((200, body)) => {
                    got = Json::parse(&body).ok();
                    break;
                }
                Ok((code, _)) if code < 500 => break,
                _ => std::thread::sleep(std::time::Duration::from_millis(1500 * (attempt + 1))),
            }
        }
        offset += 5;
        let Some(j) = got else {
            misses += 1;
            continue;
        };
        let page: Vec<Json> = j.get("rows").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|r| r.get("row").cloned()).collect();
        if page.is_empty() {
            break;
        }
        out.extend(page);
    }
    out.truncate(n);
    if out.is_empty() {
        return Err(trf("The datasets server did not answer for {}", &[&dataset]));
    }
    Ok(out)
}

/// Bundled stand-ins: generated pictures with questions whose answers are known. Offline only;
/// the score means nothing next to the real sets.
fn bundled(n: usize) -> Vec<Question> {
    let colours = [("red", [220.0, 40.0, 40.0]), ("blue", [40.0, 70.0, 220.0]), ("green", [40.0, 170.0, 60.0]), ("yellow", [235.0, 210.0, 40.0])];
    (0..n.clamp(4, 12))
        .map(|i| {
            let (name, rgb) = colours[i % colours.len()];
            let count = 1 + i % 3;
            let side = 256;
            let mut px = vec![245.0f32; side * side * 3];
            for k in 0..count {
                let x0 = 20 + k * 80;
                for y in 90..160 {
                    for x in x0..x0 + 60 {
                        px[(y * side + x) * 3..(y * side + x) * 3 + 3].copy_from_slice(&rgb);
                    }
                }
            }
            let image = Image { width: side, height: side, rgb: px };
            if i % 2 == 0 {
                Question { image, question: "What color are the squares?".into(), answers: vec![name.to_string(); 10] }
            } else {
                Question { image, question: "How many squares are there?".into(), answers: vec![count.to_string(); 10] }
            }
        })
        .collect()
}

fn questions(suite: &str, n: usize, p: &Progress) -> Result<(Vec<Question>, bool, String), String> {
    if suite == "Practice pictures" {
        let q = bundled(n);
        let note = format!("n={} drawn squares, colour and count", q.len());
        return Ok((q, true, note));
    }
    let (dataset, config, split) = source(suite);
    let fallback = |why: String| (bundled(n), false, trf("not a real score: bundled generated pictures ({})", &[&why]));
    let rows = match rows(suite, n, p) {
        Ok(r) => r,
        Err(e) if e == "stopped" => return Err(e),
        Err(e) => return Ok(fallback(e.chars().take(80).collect())),
    };
    let dir = crate::settings::dir().join("tmp").join(format!("bench-vqa-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        if p.cancelled() {
            let _ = std::fs::remove_dir_all(&dir);
            return Err("stopped".into());
        }
        p.set(0.3 + 0.2 * i as f32 / rows.len().max(1) as f32, trf("Fetching picture {} of {}", &[&(i + 1), &rows.len()]));
        let (Some(q), Some(url)) = (r.get("question").and_then(Json::as_str), r.at(&["image", "src"]).and_then(Json::as_str)) else { continue };
        let answers = answers_of(r);
        if answers.is_empty() {
            continue;
        }
        if let Some(image) = crate::bench_image::picture(url, &dir, i) {
            out.push(Question { image, question: q.to_string(), answers });
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    if out.is_empty() {
        return Ok(fallback(tr("no picture could be fetched")));
    }
    let got = out.len();
    Ok((out, true, format!("{dataset}/{config}/{split} n={got}")))
}

// ---------------------------------------------------------------------------------------------
// The run

fn mean_sd(v: &[f64]) -> (f64, f64) {
    let n = v.len().max(1) as f64;
    let m = v.iter().sum::<f64>() / n;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt())
}

/// One VQA suite on a vision-language model.
pub fn run(vlm: &Arc<Vlm>, suite: &str, n: usize, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    if !SUITES.contains(&suite) {
        return Err(trf("Unknown benchmark {}", &[&suite]));
    }
    let started = std::time::Instant::now();
    let model = vlm.folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let (qs, real, note) = questions(suite, n, p)?;
    let doc = suite == "DocVQA";
    let mut scores = Vec::new();
    let (mut enc, mut pre, mut tps) = (Vec::new(), Vec::new(), Vec::new());
    let mut samples = Vec::new();
    for (i, q) in qs.iter().enumerate() {
        if p.cancelled() {
            return Err("stopped".into());
        }
        p.set(0.5 + 0.5 * i as f32 / qs.len() as f32, trf("Answering question {} of {}", &[&(i + 1), &qs.len()]));
        let text = vlm.chat_text(&[("user".into(), 1, format!("{}\n{SHORT}", q.question))]).map_err(|e| e.to_string())?;
        let prompt = vlm.prepare(&text, std::slice::from_ref(&q.image)).map_err(|e| e.to_string())?;
        let a = vlm.generate(&prompt, MAX_NEW, |_| !p.cancelled()).map_err(|e| e.to_string())?;
        let got = a.text.trim().trim_end_matches('.').to_string();
        let score = if doc { anls(&got, &q.answers) } else { vqa_accuracy(&got, &q.answers) };
        scores.push(score);
        enc.push(a.encode_seconds);
        pre.push(a.prefill_seconds);
        if a.ids.len() > 1 {
            tps.push(a.tokens_per_second);
        }
        let mut refs = q.answers.clone();
        refs.dedup();
        let s = Sample { prompt: q.question.clone(), expected: refs.iter().take(4).cloned().collect::<Vec<_>>().join(" | "), got, correct: score >= 0.5, score };
        each(&s);
        samples.push(s);
    }
    let (acc, acc_sd) = mean_sd(&scores);
    let se = acc_sd / (scores.len().max(1) as f64).sqrt();
    let (e, e_sd) = mean_sd(&enc);
    let (pf, pf_sd) = mean_sd(&pre);
    let (t, t_sd) = mean_sd(&tps);
    let metrics = vec![
        Metric::new(if doc { "ANLS" } else { "VQA accuracy" }, acc * 100.0, Some(se * 100.0), "%"),
        Metric::new("encode", e, Some(e_sd), "s"),
        Metric::new("prefill", pf, Some(pf_sd), "s"),
        Metric::new("tokens/s", t, Some(t_sd), "/s"),
    ];
    let config = format!("{note}; greedy, max {MAX_NEW} tokens, \"{SHORT}\"{}", if real { "" } else { "; NOT A REAL SCORE" });
    Ok(Run { suite: suite.into(), task: "visual question answering".into(), model, when: now_string(), config, metrics, samples, seconds: started.elapsed().as_secs_f64() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vqa_normalisation_and_soft_accuracy() {
        assert_eq!(normalize("Two."), "2");
        assert_eq!(normalize("The Dog"), "dog");
        assert_eq!(normalize("dont"), "don't");
        assert_eq!(normalize("1,000"), "1000");
        let ten = |a: &[(&str, usize)]| a.iter().flat_map(|(s, k)| std::iter::repeat_n(s.to_string(), *k)).collect::<Vec<_>>();
        assert!((vqa_accuracy("yes", &ten(&[("yes", 10)])) - 1.0).abs() < 1e-9);
        // Two of ten agree: leaving one of them out leaves 1 match (1/3), else 2 (2/3).
        let a = vqa_accuracy("red", &ten(&[("red", 2), ("blue", 8)]));
        assert!((a - (2.0 * (1.0 / 3.0) + 8.0 * (2.0 / 3.0)) / 10.0).abs() < 1e-9);
        assert_eq!(vqa_accuracy("green", &ten(&[("red", 10)])), 0.0);
    }

    #[test]
    fn anls_matches_the_definition() {
        assert_eq!(anls("0.28", &["0.28".into()]), 1.0);
        assert!((anls("0.29", &["0.28".into()]) - 0.75).abs() < 1e-9);
        assert_eq!(anls("something else", &["0.28".into()]), 0.0);
        assert_eq!(anls("Hello  World", &["hello world".into(), "x".into()]), 1.0);
    }
}
