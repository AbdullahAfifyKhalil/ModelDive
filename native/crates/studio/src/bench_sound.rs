//! Benchmarks for models that make sound from text: MusicGen's speed (real-time factor by
//! clip length) and CLAP score (how well a generated clip matches its prompt, scored by a
//! companion CLAP model chosen in the view: 100 × the cosine of the clip's and the prompt's
//! CLAP vectors, plus whether the clip's own prompt ranks first among all the prompts), and
//! SpeechT5's speed.

use std::sync::Arc;

use crate::bench::{Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::{mark, tr, trf};
use modeldive_engine::audio_model::AudioModel;

pub const SUITES: [&str; 3] = ["Music speed", "CLAP score", "Speech speed"];

/// Short music descriptions in the style of MusicCaps captions (bundled; no download).
pub const PROMPTS: [&str; 10] = [
    "a calm piano melody",
    "fast techno with a heavy kick drum",
    "an acoustic guitar strumming folk chords",
    "a jazz trio with upright bass and brushed drums",
    "epic orchestral music with strings and brass",
    "a lo-fi hip hop beat with vinyl crackle",
    "a solo violin playing a slow sad tune",
    "an electric guitar rock riff with distortion",
    "ambient synth pads, slow and dreamy",
    "a marching band with snare drums and trumpets",
];

const SENTENCES: [&str; 5] = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning models can be inspected one layer at a time.",
    "We will meet at the station at seven in the evening.",
    "The library closes early on public holidays.",
    "Today is a sunny day and the birds are singing in the park.",
];

pub fn suites(model_type: &str) -> Vec<(&'static str, String, String, bool)> {
    if model_type == "speecht5" {
        return vec![(mark("SPEED"), "Speech speed".into(), tr("Real-time factor of SpeechT5 with its vocoder (compute seconds per second of speech, lower is faster) on bundled sentences."), true)];
    }
    vec![
        (mark("SPEED"), "Music speed".into(), tr("Real-time factor by clip length (1, 2 and 4 s): seconds of compute per second of music, with guidance (two decoder passes a step) and EnCodec decoding."), true),
        (mark("QUALITY"), "CLAP score".into(), tr("How well clips match their prompts: 100 × the cosine of a companion CLAP model's audio and text vectors, on bundled MusicCaps-style prompts; also how often a clip's own prompt ranks first."), true),
    ]
}

pub struct Settings {
    /// The CLAP folder that scores the clips.
    pub clap: String,
    pub seconds: f32,
}

fn finish(suite: &str, started: std::time::Instant, metrics: Vec<Metric>, samples: Vec<Sample>, config: String) -> Run {
    Run { suite: suite.into(), task: "sound".into(), model: String::new(), when: crate::bench::now_string(), config, metrics, samples, seconds: started.elapsed().as_secs_f64() }
}

pub fn run(model: &Arc<AudioModel>, suite: &str, n: usize, s: &Settings, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let threads = modeldive_engine::pool::size();
    match (model.as_ref(), suite) {
        (AudioModel::MusicGen(m), "Music speed") => {
            let mut metrics = Vec::new();
            let mut samples = Vec::new();
            for (i, secs) in [1.0f32, 2.0, 4.0].into_iter().enumerate() {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                p.set(i as f32 / 3.0, trf("Composing {} s", &[&secs]));
                let o = modeldive_engine::musicgen::Options { steps: m.steps_for(secs).min(m.max_positions.saturating_sub(1)), guidance: m.default_guidance, sample: true, top_k: m.default_top_k, temperature: m.default_temperature, seed: i as u64 };
                let t0 = std::time::Instant::now();
                let g = m.generate(&m.tokenize(PROMPTS[i]), &o, |_| !p.cancelled()).map_err(|e| e.to_string())?;
                let took = t0.elapsed().as_secs_f64();
                let audio = g.audio.len() as f64 / g.sampling_rate as f64;
                let rtf = took / audio.max(1e-9);
                metrics.push(Metric::new(&format!("real-time factor at {secs:.0} s"), rtf, None, "×"));
                let sample = Sample { prompt: PROMPTS[i].into(), expected: format!("{secs:.0} s"), got: format!("{audio:.2} s in {took:.2} s · {:.1} steps/s", o.steps as f64 / took.max(1e-9)), correct: true, score: rtf };
                each(&sample);
                samples.push(sample);
            }
            let config = format!("guidance {:.1}, top-k {}, {} codebooks; threads={threads}", m.default_guidance, m.default_top_k, m.codebooks);
            Ok(finish(suite, started, metrics, samples, config))
        }
        (AudioModel::MusicGen(m), "CLAP score") => {
            if s.clap.is_empty() {
                return Err(tr("Choose a companion CLAP model (e.g. laion/clap-htsat-unfused) to score the clips."));
            }
            p.set(0.02, tr("Loading the CLAP model"));
            let clap = modeldive_engine::clap::open(std::path::Path::new(&s.clap)).map_err(|e| e.to_string())?;
            let n = n.clamp(1, PROMPTS.len());
            let texts: Vec<Vec<f32>> = PROMPTS[..n].iter().map(|t| clap.text_embed(t).map(|e| e.0)).collect::<Result<_, _>>().map_err(|e| e.to_string())?;
            let mut samples = Vec::new();
            let (mut sum, mut top1, mut gen_secs, mut audio_secs) = (0f64, 0usize, 0f64, 0f64);
            for (i, prompt) in PROMPTS[..n].iter().enumerate() {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                p.set(0.05 + 0.9 * i as f32 / n as f32, trf("Composing clip {} of {}", &[&(i + 1), &n]));
                let o = modeldive_engine::musicgen::Options { steps: m.steps_for(s.seconds).min(m.max_positions.saturating_sub(1)), guidance: m.default_guidance, sample: true, top_k: m.default_top_k, temperature: m.default_temperature, seed: i as u64 };
                let t0 = std::time::Instant::now();
                let g = m.generate(&m.tokenize(prompt), &o, |_| !p.cancelled()).map_err(|e| e.to_string())?;
                gen_secs += t0.elapsed().as_secs_f64();
                audio_secs += g.audio.len() as f64 / g.sampling_rate as f64;
                let wave = modeldive_engine::audio::resample(&g.audio, g.sampling_rate, clap.sample_rate);
                let a = clap.audio(&wave, |_, _| {}).map_err(|e| e.to_string())?;
                let cos: Vec<f32> = texts.iter().map(|t| modeldive_engine::clip::dot(&a.embedding, t)).collect();
                let own = cos[i];
                let best = cos.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map_or(0, |b| b.0);
                sum += 100.0 * own.max(0.0) as f64;
                top1 += usize::from(best == i);
                let sample = Sample { prompt: prompt.to_string(), expected: prompt.to_string(), got: trf("CLAP {} · closest prompt: {}", &[&format!("{:.1}", 100.0 * own), &PROMPTS[best]]), correct: best == i, score: 100.0 * own as f64 };
                each(&sample);
                samples.push(sample);
            }
            let metrics = vec![Metric::new("CLAP score", sum / n as f64, None, ""), crate::bench_image::accuracy(top1, n), Metric::new("real-time factor", gen_secs / audio_secs.max(1e-9), None, "×")];
            let name = std::path::Path::new(&s.clap).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
            let config = format!("{n} bundled prompts, {:.1} s clips, sampled (seed = prompt index), guidance {:.1}; scored by {name} (100 × cosine, clips resampled to {} Hz); accuracy = own prompt ranks first of {n}; threads={threads}", s.seconds, m.default_guidance, clap.sample_rate);
            Ok(finish(suite, started, metrics, samples, config))
        }
        (AudioModel::SpeechT5(m), "Speech speed") => {
            let spk = m.default_speaker.clone().unwrap_or_else(|| vec![0.0; m.speaker_dim]);
            let (mut compute, mut audio) = (0f64, 0f64);
            let mut samples = Vec::new();
            let n = n.clamp(1, SENTENCES.len());
            for (i, text) in SENTENCES[..n].iter().enumerate() {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                p.set(i as f32 / n as f32, trf("Speaking sentence {} of {}", &[&(i + 1), &n]));
                let t0 = std::time::Instant::now();
                let r = m.synthesize(Ok(text), &spk, &Default::default(), |_, _| !p.cancelled()).map_err(|e| e.to_string())?;
                let took = t0.elapsed().as_secs_f64();
                let secs = r.waveform.len() as f64 / r.sample_rate.max(1) as f64;
                compute += took;
                audio += secs;
                let sample = Sample { prompt: text.to_string(), expected: String::new(), got: format!("{secs:.2} s of speech in {took:.2} s ({} mel frames)", r.frames), correct: true, score: took / secs.max(1e-9) };
                each(&sample);
                samples.push(sample);
            }
            let metrics = vec![Metric::new("real-time factor", compute / audio.max(1e-9), None, "×"), Metric::new("speech seconds per second", audio / compute.max(1e-9), None, "/s")];
            Ok(finish(suite, started, metrics, samples, format!("{n} bundled sentences, the shipped speaker, pre-net dropout 0.5; threads={threads}")))
        }
        _ => Err(tr("This test does not fit the open model.")),
    }
}
