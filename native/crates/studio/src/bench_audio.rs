//! Benchmarks for speech and sound models: word and character error rate on LibriSpeech
//! test-clean (through the Hugging Face datasets-server, with retries; when it cannot be reached,
//! a bundled fallback of sentences spoken by the system voice, labelled as such), a small sound
//! classification check, and speed as the real-time factor.

use std::sync::Arc;

use crate::bench::{Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::{tr, trf};
use modeldive_core::Json;
use modeldive_engine::audio_model::{error_rate, AudioModel};
use modeldive_engine::whisper::Whisper;

/// Sentences for the fallback set (spoken with the system voice when LibriSpeech cannot be fetched).
const FALLBACK: [&str; 8] = [
    "The quick brown fox jumps over the lazy dog.",
    "Please call Stella and ask her to bring these things with her from the store.",
    "Machine learning models can be inspected one layer at a time.",
    "Today is a sunny day and the birds are singing in the park.",
    "She sells sea shells by the sea shore.",
    "A large fawn jumped quickly over white zinc boxes.",
    "We will meet at the station at seven in the evening.",
    "The library closes early on public holidays.",
];

/// The runner for the open speech model.
pub enum Model {
    Whisper(Arc<Whisper>),
    Other(Arc<AudioModel>),
}

fn transcribe(m: &Model, samples: &[f32]) -> Result<String, String> {
    match m {
        Model::Whisper(w) => {
            let o = modeldive_engine::whisper::Options { language: Some("en".into()), ..Default::default() };
            w.transcribe_live(samples, &o, |_| modeldive_engine::inspect::Flow::Continue).map(|t| t.text).map_err(|e| e.to_string())
        }
        Model::Other(a) => match a.as_ref() {
            AudioModel::Speech(s) if s.task() == "ctc" => {
                let out = s.forward(samples, &[], |_, _| {}).map_err(|e| e.to_string())?;
                Ok(s.ctc_decode(&out).text)
            }
            _ => Err(tr("This benchmark needs a speech recogniser (Whisper or a CTC model).")),
        },
    }
}

/// Clips with their reference text: LibriSpeech, else the spoken fallback. (clips, real, note)
fn clips(n: usize, p: &Progress) -> Result<(Vec<(Vec<f32>, String)>, bool, String), String> {
    let dir = crate::settings::dir().join("tmp").join("bench-audio");
    let _ = std::fs::create_dir_all(&dir);
    if std::env::var_os("MODELDIVE_BENCH_OFFLINE").is_none() {
        if let Ok(rows) = crate::bench::fetch_rows("openslr/librispeech_asr", "clean", "test", n, p) {
            let mut out = Vec::new();
            for (i, r) in rows.iter().enumerate() {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                let row = r.get("row").unwrap_or(r);
                let text = row.get("text").and_then(Json::as_str).unwrap_or("").to_string();
                let src = row.get("audio").and_then(Json::as_array).and_then(|a| a.first()).and_then(|a| a.get("src")).and_then(Json::as_str).unwrap_or("");
                if src.is_empty() || text.is_empty() {
                    continue;
                }
                p.set(i as f32 / rows.len().max(1) as f32, trf("Fetching clip {} of {}", &[&(i + 1), &rows.len()]));
                let file = dir.join(format!("libri-{i}.wav"));
                let mut ok = false;
                for _ in 0..3 {
                    if crate::net::download(&crate::net::Request::get(src).timeout(60), &file).is_ok_and(|c| c < 400) {
                        ok = true;
                        break;
                    }
                }
                if let (true, Ok(s)) = (ok, modeldive_engine::audio::load(&file)) {
                    out.push((s, text));
                }
            }
            if !out.is_empty() {
                return Ok((out, true, format!("LibriSpeech test-clean, first {} utterances", rows.len())));
            }
        }
    }
    // Fallback: the system voice reads bundled sentences (macOS `say`, written to a file only).
    let mut out = Vec::new();
    for (i, s) in FALLBACK.iter().take(n.max(1)).enumerate() {
        let file = dir.join(format!("say-{i}.wav"));
        if !file.exists() {
            let ok = std::process::Command::new("say").args(["-o"]).arg(&file).args(["--data-format=LEI16@16000", s]).status().is_ok_and(|st| st.success());
            if !ok {
                break;
            }
        }
        if let Ok(samples) = modeldive_engine::audio::load(&file) {
            out.push((samples, s.to_string()));
        }
    }
    if out.is_empty() {
        return Err(tr("LibriSpeech could not be fetched and there is no system voice to make the fallback clips."));
    }
    Ok((out, false, tr("FALLBACK: bundled sentences spoken by the system voice (LibriSpeech could not be fetched); not comparable with published scores")))
}

/// The practice sentence in lengths of 1, 5 and 15 seconds: the work for a second of sound, and
/// for a codec how much of the sound is left when it is turned to tokens and back.
fn speed(m: &Model, p: &Progress, each: &dyn Fn(&Sample)) -> Result<(Vec<Metric>, Vec<Sample>, String), String> {
    let path = crate::practice_data::example("sound").ok_or_else(|| tr("The practice sound could not be written."))?;
    let clip = modeldive_engine::audio::load(std::path::Path::new(&path)).map_err(|e| e.to_string())?;
    if clip.is_empty() {
        return Err(tr("The practice sound could not be written."));
    }
    let rate = match m {
        Model::Other(a) => match a.as_ref() {
            AudioModel::Encodec(e) => e.sampling_rate,
            AudioModel::Clap(c) => c.sample_rate,
            _ => 16000,
        },
        Model::Whisper(_) => 16000,
    };
    let voice = modeldive_engine::audio::resample(&clip, 16000, rate);
    let (mut compute, mut audio) = (0f64, 0f64);
    let (mut kept, mut lost) = (0f64, 0f64);
    let mut samples = Vec::new();
    for (i, secs) in [1usize, 5, 15].into_iter().enumerate() {
        if p.cancelled() {
            return Err("stopped".into());
        }
        p.set(i as f32 / 3.0, trf("Listening to clip {} of {}", &[&(i + 1), &3]));
        let wave: Vec<f32> = voice.iter().copied().cycle().take(secs * rate as usize).collect();
        let t0 = std::time::Instant::now();
        let fail = |e: modeldive_core::Error| e.to_string();
        match m {
            Model::Whisper(_) => drop(transcribe(m, &wave)?),
            Model::Other(a) => match a.as_ref() {
                AudioModel::Speech(s) => drop(s.forward(&wave, &[], |_, _| {}).map_err(fail)?),
                AudioModel::Ast(s) => drop(s.forward(&wave, |_| {}).map_err(fail)?),
                AudioModel::Clap(c) => drop(c.audio(&wave, |_, _| {}).map_err(fail)?),
                AudioModel::Encodec(e) => {
                    let both: Vec<f32> = wave.iter().flat_map(|v| std::iter::repeat_n(*v, e.channels.max(1))).collect();
                    let code = e.encode(&both, None);
                    let back = e.decode(&code.codes, code.scale);
                    kept += both.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
                    lost += both.iter().zip(back.iter().chain(std::iter::repeat(&0.0))).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>();
                }
                _ => return Err(tr("This test does not fit the open model.")),
            },
        }
        let took = t0.elapsed().as_secs_f64();
        compute += took;
        audio += secs as f64;
        let sample = Sample { prompt: format!("{secs} s"), expected: String::new(), got: format!("{took:.2} s"), correct: true, score: took / secs as f64 };
        each(&sample);
        samples.push(sample);
    }
    let mut metrics = vec![Metric::new("real-time factor", compute / audio, None, "×"), Metric::new("audio seconds per second", audio / compute.max(1e-9), None, "/s")];
    if kept > 0.0 {
        metrics.push(Metric::new("signal to noise after coding", 10.0 * (kept / lost.max(1e-12)).log10(), None, "dB"));
    }
    Ok((metrics, samples, format!("the practice sentence at 1, 5 and 15 s, {rate} Hz; threads={}", modeldive_engine::pool::size())))
}

pub fn run(m: &Model, suite: &str, n: usize, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    if suite == "Audio speed" {
        let (metrics, samples, config) = speed(m, p, each)?;
        return Ok(Run { suite: suite.into(), task: "speech".into(), model: String::new(), when: crate::bench::now_string(), config, metrics, samples, seconds: started.elapsed().as_secs_f64() });
    }
    let (data, real, note) = clips(n.clamp(1, 200), p)?;
    let finish = |metrics, samples, config| Run { suite: suite.into(), task: "speech".into(), model: String::new(), when: crate::bench::now_string(), config, metrics, samples, seconds: started.elapsed().as_secs_f64() };
    let mut samples = Vec::new();
    let (mut we, mut wn, mut ce, mut cn) = (0, 0, 0, 0);
    let (mut compute, mut audio) = (0f64, 0f64);
    let mut right = 0;
    for (i, (s, text)) in data.iter().enumerate() {
        if p.cancelled() {
            return Err("stopped".into());
        }
        p.set(i as f32 / data.len() as f32, trf("Listening to clip {} of {}", &[&(i + 1), &data.len()]));
        let t0 = std::time::Instant::now();
        let sample = if suite == "Sound classes" {
            let Model::Other(a) = m else { return Err(tr("Sound classes needs a sound classifier (AST or a wav2vec 2.0 classifier).")) };
            let labels = match a.as_ref() {
                AudioModel::Ast(ast) => {
                    let out = ast.forward(s, |_| {}).map_err(|e| e.to_string())?;
                    modeldive_engine::audio_model::top_k(&out.logits, 3, true).into_iter().map(|(i, p)| (ast.labels.get(i).cloned().unwrap_or_default(), p)).collect::<Vec<_>>()
                }
                AudioModel::Speech(sp) if sp.task() == "classify" => {
                    let out = sp.forward(s, &[], |_, _| {}).map_err(|e| e.to_string())?;
                    modeldive_engine::audio_model::top_k(&out.logits, 3, false).into_iter().map(|(i, p)| (sp.labels()[i].clone(), p)).collect()
                }
                _ => return Err(tr("Sound classes needs a sound classifier (AST or a wav2vec 2.0 classifier).")),
            };
            let hit = labels.iter().any(|(l, _)| l.to_lowercase().contains("speech") || l.to_lowercase().contains("speak"));
            right += hit as usize;
            Sample { prompt: text.clone(), expected: "speech".into(), got: labels.iter().map(|(l, p)| format!("{l} {:.0}%", p * 100.0)).collect::<Vec<_>>().join(", "), correct: hit, score: labels.first().map_or(0.0, |l| l.1 as f64) }
        } else {
            let got = transcribe(m, s)?;
            let (e, n) = error_rate(text, &got, false);
            let (c, k) = error_rate(text, &got, true);
            we += e;
            wn += n;
            ce += c;
            cn += k;
            Sample { prompt: format!("#{i}"), expected: text.clone(), got, correct: e == 0, score: e as f64 / n.max(1) as f64 }
        };
        compute += t0.elapsed().as_secs_f64();
        audio += s.len() as f64 / 16000.0;
        each(&sample);
        samples.push(sample);
    }
    let fake = if real { "" } else { "; NOT A REAL SCORE" };
    let rtf = Metric::new("real-time factor", compute / audio.max(1e-9), None, "×");
    let config = format!("{note}; {} clips, {:.1} s of audio{fake}; threads={}", samples.len(), audio, modeldive_engine::pool::size());
    match suite {
        "Sound classes" => Ok(finish(vec![crate::bench_image::accuracy(right, samples.len()), rtf], samples, config)),
        _ => Ok(finish(vec![Metric::new("WER", 100.0 * we as f64 / wn.max(1) as f64, None, "%"), Metric::new("CER", 100.0 * ce as f64 / cn.max(1) as f64, None, "%"), rtf], samples, config)),
    }
}
