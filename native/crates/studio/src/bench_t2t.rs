//! Benchmarks for encoder–decoder (text-to-text) models: translation BLEU and chrF on
//! FLORES-101 devtest or WMT14 test rows, summarisation ROUGE-1/2/L/Lsum on CNN/DailyMail or
//! XSum test rows, and speed (written tokens per second, greedy and with four beams). Rows come
//! from the Hugging Face datasets-server; when it cannot be reached a tiny bundled sample of
//! original sentences is used instead and the run says so (not a real score).

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::inspect::Flow;
use modeldive_engine::seq2seq::{Family, GenConfig, Seq2Seq};

use crate::bench::{fetch_rows, now_string, Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::trf;
use crate::text_metrics;

/// The suites: (name, dataset, config, split).
pub const SUITES: &[(&str, &str, &str, &str)] = &[
    ("FLORES-101", "gsarti/flores_101", "all", "devtest"),
    ("WMT14 en-de", "wmt/wmt14", "de-en", "test"),
    ("WMT14 en-fr", "wmt/wmt14", "fr-en", "test"),
    ("CNN/DailyMail", "abisee/cnn_dailymail", "3.0.0", "test"),
    ("XSum", "EdinburghNLP/xsum", "default", "test"),
    ("t2t speed", "", "", ""),
];

/// Languages the suites know: (FLORES ISO 639-3, ISO 639-1, mBART code, NLLB code).
const LANGS: &[(&str, &str, &str, &str)] = &[
    ("eng", "en", "en_XX", "eng_Latn"),
    ("deu", "de", "de_DE", "deu_Latn"),
    ("fra", "fr", "fr_XX", "fra_Latn"),
    ("ara", "ar", "ar_AR", "arb_Arab"),
    ("ron", "ro", "ro_RO", "ron_Latn"),
    ("spa", "es", "es_XX", "spa_Latn"),
    ("ita", "it", "it_IT", "ita_Latn"),
    ("rus", "ru", "ru_RU", "rus_Cyrl"),
    ("zho_simpl", "zh", "zh_CN", "zho_Hans"),
    ("jpn", "ja", "ja_XX", "jpn_Jpan"),
    ("hin", "hi", "hi_IN", "hin_Deva"),
    ("tur", "tr", "tr_TR", "tur_Latn"),
];

/// Original sentences with translations, for when the datasets-server is down.
const SAMPLE_TRANSLATION: &[(&str, &str, &str, &str)] = &[
    ("The museum opens at nine in the morning.", "Das Museum öffnet um neun Uhr morgens.", "Le musée ouvre à neuf heures du matin.", "يفتح المتحف في التاسعة صباحاً."),
    ("My brother lives in a small house near the river.", "Mein Bruder wohnt in einem kleinen Haus am Fluss.", "Mon frère habite dans une petite maison près de la rivière.", "يعيش أخي في بيت صغير قرب النهر."),
    ("We need more time to finish the report.", "Wir brauchen mehr Zeit, um den Bericht fertigzustellen.", "Nous avons besoin de plus de temps pour terminer le rapport.", "نحتاج إلى مزيد من الوقت لإنهاء التقرير."),
    ("The train was late because of the snow.", "Der Zug hatte wegen des Schnees Verspätung.", "Le train était en retard à cause de la neige.", "تأخر القطار بسبب الثلج."),
    ("She reads a new book every week.", "Sie liest jede Woche ein neues Buch.", "Elle lit un nouveau livre chaque semaine.", "تقرأ كتاباً جديداً كل أسبوع."),
];
const SAMPLE_SUMMARY: &[(&str, &str)] = &[
    ("The town council met on Monday evening to discuss the new bicycle lanes. After two hours of debate, members voted seven to two in favour of building lanes on the three busiest streets. Work is expected to start in the spring and to last about four months. Shop owners asked that deliveries still be allowed in the early morning.", "The council voted to build bicycle lanes on three busy streets, starting in spring."),
    ("A small bakery in the old quarter has won the regional bread prize for the third year in a row. The owner, who opened the shop twenty years ago, said the secret is a slow overnight rise and flour from a local mill. Queues now form before the doors open at six.", "A local bakery won the regional bread prize for the third year running."),
    ("Heavy rain caused the river to rise by almost two metres overnight. Several roads near the bridge were closed and residents of low houses were asked to move their cars. The water began to fall again by the afternoon and no injuries were reported.", "Overnight rain raised the river and closed roads, but no one was hurt."),
];

fn text(row: &Json, keys: &[&str]) -> String {
    keys.iter().find_map(|k| row.get(k).and_then(Json::as_str)).unwrap_or("").to_string()
}

/// The language pair a model translates: (source FLORES code, target FLORES code, source code
/// for the model, target code for the model, text prefix).
pub fn pair_for(m: &Seq2Seq, want: Option<&str>) -> (String, String, Option<String>, Option<String>, String) {
    let three = |two: &str| LANGS.iter().find(|l| l.1 == two).map(|l| l.0.to_string());
    let wanted = |task: &str| want.is_none_or(|w| three(task.rsplit('_').next().unwrap_or("")).as_deref() == Some(w));
    if let Some((task, _)) = m.tasks.iter().find(|(k, _)| k.starts_with("translation_") && wanted(k)) {
        let parts: Vec<&str> = task.trim_start_matches("translation_").split("_to_").collect();
        if let (Some(a), Some(b)) = (parts.first().and_then(|a| three(a)), parts.get(1).and_then(|b| three(b))) {
            let prefix = m.config_for_task(task).1;
            return (a, b, None, None, prefix);
        }
    }
    let (langs, _) = m.languages();
    if !langs.is_empty() && m.family != Family::Marian {
        let code = |l: &(&str, &str, &str, &str)| -> Option<String> { [l.2, l.3, l.1].into_iter().find(|c| langs.iter().any(|(x, _)| x == c || *x == format!("__{c}__"))).map(str::to_string) };
        let src = LANGS.iter().find(|l| l.0 == "eng").and_then(code);
        let tgt = LANGS.iter().filter(|l| l.0 != "eng" && want.is_none_or(|w| w == l.0)).find_map(|l| code(l).map(|c| (l.0, c)));
        if let (Some(s), Some((t3, t))) = (src, tgt) {
            return ("eng".into(), t3.into(), Some(s), Some(t), String::new());
        }
    }
    // Marian: the pair is in the model's name (opus-mt-en-ar), else English → German.
    let name = format!("{} {}", m.folder.display(), std::fs::read_to_string(m.folder.join("config.json")).ok().and_then(|t| Json::parse(&t).ok()).and_then(|c| c.get("_name_or_path").and_then(Json::as_str).map(str::to_string)).unwrap_or_default());
    if let Some(i) = name.find("opus-mt-") {
        let rest: Vec<&str> = name[i + 8..].split(['-', '/', ' ']).collect();
        if let (Some(a), Some(b)) = (rest.first().and_then(|a| three(a)), rest.get(1).and_then(|b| three(b))) {
            return (a, b, None, None, String::new());
        }
    }
    if std::env::var("MODELDIVE_T2T_PAIR").is_ok_and(|p| p.contains('-')) {
        let p = std::env::var("MODELDIVE_T2T_PAIR").unwrap_or_default();
        let (a, b) = p.split_once('-').unwrap_or(("en", "de"));
        return (three(a).unwrap_or_else(|| "eng".into()), three(b).unwrap_or_else(|| "deu".into()), None, None, String::new());
    }
    ("eng".into(), "deu".into(), None, None, String::new())
}

fn finish(suite: &str, m: &Seq2Seq, metrics: Vec<Metric>, samples: Vec<Sample>, started: std::time::Instant, config: String) -> Run {
    Run { suite: suite.into(), task: "text-to-text".into(), model: m.folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), when: now_string(), config, metrics, samples, seconds: started.elapsed().as_secs_f64() }
}

/// Generate for one source text with the source cut to `max_src` tokens (end token kept).
fn generate(m: &Seq2Seq, source: &str, lang: Option<&str>, g: &GenConfig, max_src: usize, p: &Progress) -> Result<(String, usize, f64), String> {
    let (mut pieces, mut ids) = m.tokenize_lang(source, lang);
    if ids.len() > max_src {
        let last = ids[ids.len() - 1];
        ids.truncate(max_src - 1);
        ids.push(last);
        pieces.truncate(max_src);
    }
    let started = std::time::Instant::now();
    let (_, out) = m.generate_ids(&ids, pieces, g, |_| if p.cancelled() { Flow::Stop } else { Flow::Continue }).map_err(|e| e.to_string())?;
    if p.cancelled() {
        return Err("stopped".into());
    }
    Ok((m.detokenize(&out.ids), out.ids.len(), started.elapsed().as_secs_f64()))
}

/// Run one text-to-text suite on up to `n` rows.
pub fn run(m: &Arc<Seq2Seq>, suite: &str, n: usize, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let Some(&(_, dataset, config, split)) = SUITES.iter().find(|s| s.0 == suite) else { return Err(trf("Unknown text-to-text benchmark {}", &[&suite])) };
    let mut samples = Vec::new();
    if suite == "t2t speed" {
        let (_, _, sl, tl, prefix) = pair_for(m, None);
        let text = format!("{prefix}{}", SAMPLE_TRANSLATION.iter().map(|r| r.0).collect::<Vec<_>>().join(" "));
        let mut metrics = Vec::new();
        for beams in [1usize, 4] {
            let mut g = m.config_for(m.gen.clone(), tl.as_deref());
            g.num_beams = beams;
            g.do_sample = false;
            g.max_length = 65;
            g.min_length = 0;
            let (mut tokens, mut secs) = (0usize, 0f64);
            for _ in 0..3 {
                let (_, k, s) = generate(m, &text, sl.as_deref(), &g, 512, p)?;
                tokens += k;
                secs += s;
            }
            metrics.push(Metric::new(&format!("tokens/s ({beams} beam{})", if beams == 1 { "" } else { "s" }), tokens as f64 / secs.max(1e-9), None, "/s"));
        }
        return Ok(finish(suite, m, metrics, samples, started, format!("threads={} written≤64", modeldive_engine::pool::size())));
    }
    let summarise = matches!(suite, "CNN/DailyMail" | "XSum");
    let fetched = fetch_rows(dataset, config, split, n, p);
    let (rows, bundled) = match fetched {
        Ok(r) if !r.is_empty() => (r, false),
        Err(e) if e == "stopped" => return Err(e),
        _ => (Vec::new(), true),
    };
    let (mut hyps, mut refs) = (Vec::new(), Vec::new());
    let want = match suite {
        "WMT14 en-de" => Some("deu"),
        "WMT14 en-fr" => Some("fra"),
        _ => None,
    };
    let (src3, tgt3, sl, tl, tprefix) = pair_for(m, want);
    let two = |l3: &str| LANGS.iter().find(|l| l.0 == l3).map(|l| l.1).unwrap_or("en");

    let (g, prefix) = if summarise {
        let (g, pre) = m.config_for_task("summarization");
        (g, pre)
    } else {
        let task = m.tasks.iter().find(|(k, _)| k.starts_with("translation_") && k.ends_with(&format!("_to_{}", two(&tgt3)))).map(|(k, _)| k.clone()).unwrap_or_default();
        let g = if task.is_empty() { m.gen.clone() } else { m.config_for_task(&task).0 };
        (m.config_for(g, tl.as_deref()), tprefix)
    };
    let col = |l: &str| format!("sentence_{l}");
    let pairs: Vec<(String, String)> = if bundled {
        if summarise {
            SAMPLE_SUMMARY.iter().map(|(a, s)| (a.to_string(), s.to_string())).collect()
        } else {
            let pick = |r: &(&'static str, &'static str, &'static str, &'static str)| -> &'static str { match tgt3.as_str() {
                "fra" => r.2,
                "ara" => r.3,
                _ => r.1,
            } };
            SAMPLE_TRANSLATION.iter().map(|r| (r.0.to_string(), pick(r).to_string())).collect()
        }
    } else {
        rows.iter()
            .map(|r| match suite {
                "CNN/DailyMail" => (text(r, &["article"]), text(r, &["highlights"])),
                "XSum" => (text(r, &["document"]), text(r, &["summary"])),
                "FLORES-101" => (text(r, &[&col(&src3)]), text(r, &[&col(&tgt3)])),
                _ => {
                    let t = r.get("translation").cloned().unwrap_or(Json::Null);
                    let tgt = if suite.ends_with("fr") { "fr" } else { "de" };
                    (text(&t, &["en"]), text(&t, &[tgt]))
                }
            })
            .filter(|(a, b)| !a.is_empty() && !b.is_empty())
            .collect()
    };
    let total = pairs.len();
    let mut written = 0usize;
    let mut gen_secs = 0f64;
    for (i, (source, reference)) in pairs.into_iter().enumerate() {
        p.set(i as f32 / total.max(1) as f32, trf("Generating {} of {}", &[&(i + 1), &total]));
        let (hyp, k, s) = generate(m, &format!("{prefix}{source}"), sl.as_deref(), &g, 512, p)?;
        written += k;
        gen_secs += s;
        let score = if summarise { text_metrics::rouge_one(&reference, &hyp).l * 100.0 } else { text_metrics::chrf(std::slice::from_ref(&hyp), std::slice::from_ref(&reference)) };
        let s = Sample { prompt: source.chars().take(300).collect(), expected: reference.clone(), got: hyp.clone(), correct: score > 0.0, score };
        each(&s);
        samples.push(s);
        hyps.push(hyp);
        refs.push(reference);
    }
    if hyps.is_empty() {
        return Err(trf("No usable rows came back from {}", &[&dataset]));
    }
    let mut metrics = if summarise {
        // rouge-score keeps sentences apart by newlines for ROUGE-Lsum.
        let split = |t: &str| t.replace(". ", ".\n");
        let r = text_metrics::rouge(&hyps.iter().map(|h| split(h)).collect::<Vec<_>>(), &refs.iter().map(|h| split(h)).collect::<Vec<_>>());
        vec![Metric::new("ROUGE-1", r.r1, None, ""), Metric::new("ROUGE-2", r.r2, None, ""), Metric::new("ROUGE-L", r.l, None, ""), Metric::new("ROUGE-Lsum", r.lsum, None, "")]
    } else {
        let b = text_metrics::bleu(&hyps, &refs);
        vec![Metric::new("BLEU", b.score, None, ""), Metric::new("chrF", text_metrics::chrf(&hyps, &refs), None, "")]
    };
    metrics.push(Metric::new("tokens/s", written as f64 / gen_secs.max(1e-9), None, "/s"));
    let source = if bundled { "bundled sample (datasets-server unreachable; not a real score)".to_string() } else { format!("{dataset}/{split}") };
    let pair = if summarise { String::new() } else { format!(" {}→{}", two(&src3), two(&tgt3)) };
    let sig = if summarise { "rouge-score, no stemmer".to_string() } else { format!("BLEU {}", text_metrics::BLEU_SIGNATURE) };
    Ok(finish(suite, m, metrics, samples, started, format!("{source}{pair} n={} beams={} · {sig}", hyps.len(), g.num_beams)))
}
