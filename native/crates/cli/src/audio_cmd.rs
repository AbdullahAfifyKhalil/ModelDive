//! `modeldive audio MODEL INPUT [OPTIONS…]`: run any audio model ModelDive knows (Whisper,
//! wav2vec 2.0 / HuBERT / WavLM, AST, VITS) and print JSON.
//!
//! INPUT is a sound file (speech recognition, classification, embeddings) or text (VITS).
//! Options: `timestamps`, `lang=xx`, `translate`, `out=file.wav` (VITS), `dump=dir` (raw f32
//! features / logits / waveform for parity scripts), `noise` (VITS: the model's own noise scales).

use modeldive_core::{obj, Json, Result};
use modeldive_engine::audio_model::{self, AudioModel};

pub fn audio_cmd(model: &std::path::Path, rest: &[String]) -> Result<Json> {
    let input = rest.first().ok_or_else(|| modeldive_core::Error::new("usage: audio MODEL INPUT [timestamps] [lang=xx] [translate] [out=f.wav] [dump=dir]"))?;
    let flag = |k: &str| rest.iter().any(|a| a == k);
    let opt = |k: &str| rest.iter().find_map(|a| a.strip_prefix(&format!("{k}=")).map(str::to_string));
    let dump = opt("dump").map(std::path::PathBuf::from);
    if let Some(d) = &dump {
        std::fs::create_dir_all(d)?;
    }
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let t0 = std::time::Instant::now();
    let m = audio_model::open(model)?;
    let loaded = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let samples = if matches!(m, AudioModel::Vits(_) | AudioModel::MusicGen(_) | AudioModel::SpeechT5(_) | AudioModel::Clap(_)) { Vec::new() } else { modeldive_engine::audio::load(std::path::Path::new(input))? };
    let seconds = samples.len() as f64 / 16000.0;
    let mut extra = None;
    let mut out = match &m {
        AudioModel::Whisper(w) => {
            let options = modeldive_engine::whisper::Options {
                language: opt("lang"),
                task: if flag("translate") { modeldive_engine::whisper::Task::Translate } else { modeldive_engine::whisper::Task::Transcribe },
                timestamps: flag("timestamps"),
                ..Default::default()
            };
            let mut mel0 = Vec::new();
            let t = w.transcribe_live(&samples, &options, |e| {
                if let modeldive_engine::whisper::Event::Mel { window: 0, mel, .. } = e {
                    mel0 = mel.to_vec();
                }
                modeldive_engine::inspect::Flow::Continue
            })?;
            if let Some(d) = &dump {
                std::fs::write(d.join("mel.f32"), bytes(&mel0))?;
            }
            let segs: Vec<Json> = t.segments.iter().map(|(a, b, s)| obj! { "start" => *a as f64, "end" => *b as f64, "text" => s.clone() }).collect();
            let words: Vec<Json> = t.words.iter().map(|w| obj! { "text" => w.text.clone(), "start" => w.start as f64, "end" => w.end as f64, "confidence" => w.confidence as f64 }).collect();
            obj! { "text" => t.text.clone(), "language" => t.language.clone(), "language_probability" => t.language_probability as f64, "ids" => t.ids.clone(), "segments" => Json::Array(segs), "words" => Json::Array(words) }
        }
        AudioModel::Speech(s) => {
            let o = s.forward(&samples, &[], |_, _| {})?;
            if let Some(d) = &dump {
                std::fs::write(d.join("features.f32"), bytes(&o.features))?;
                std::fs::write(d.join("logits.f32"), bytes(&o.logits))?;
                std::fs::write(d.join("pooled.f32"), bytes(&o.pooled))?;
            }
            let mut j = obj! { "frames" => o.frames, "classes" => o.classes, "task" => s.task() };
            match s.task() {
                "ctc" => {
                    let c = s.ctc_decode(&o);
                    let words: Vec<Json> = c.words.iter().map(|w| obj! { "text" => w.text.clone(), "start" => w.start as f64, "end" => w.end as f64, "confidence" => w.confidence as f64 }).collect();
                    j.insert("text", c.text.clone());
                    j.insert("frame_ids", c.frame_ids.clone());
                    j.insert("words", Json::Array(words));
                }
                "classify" => {
                    let top: Vec<Json> = audio_model::top_k(&o.logits, 5, false).iter().map(|(i, p)| obj! { "label" => s.labels()[*i].clone(), "id" => *i, "p" => *p as f64 }).collect();
                    j.insert("top", Json::Array(top));
                }
                _ => j.insert("embedding_size", o.pooled.len()),
            }
            j
        }
        AudioModel::Ast(a) => {
            let o = a.forward(&samples, |_| {})?;
            if let Some(d) = &dump {
                std::fs::write(d.join("input.f32"), bytes(&o.input))?;
                std::fs::write(d.join("logits.f32"), bytes(&o.logits))?;
            }
            let top: Vec<Json> = audio_model::top_k(&o.logits, 5, true).iter().map(|(i, p)| obj! { "label" => a.labels.get(*i).cloned().unwrap_or_default(), "id" => *i, "p" => *p as f64 }).collect();
            obj! { "top" => Json::Array(top), "tokens" => o.tokens }
        }
        AudioModel::Vits(v) => {
            let options = if flag("noise") { v.defaults() } else { v.deterministic() };
            let s = v.synthesize(input, &options, |_| {})?;
            if let Some(d) = &dump {
                std::fs::write(d.join("waveform.f32"), bytes(&s.waveform))?;
            }
            if let Some(path) = opt("out") {
                std::fs::write(path, modeldive_engine::vits::wav_bytes(&s.waveform, s.sample_rate))?;
            }
            obj! { "ids" => s.ids.clone(), "durations" => s.durations.clone(), "samples" => s.waveform.len(), "sample_rate" => s.sample_rate as i64, "seconds_audio" => s.waveform.len() as f64 / s.sample_rate as f64 }
        }
        AudioModel::MusicGen(g) => {
            let num = |k: &str, d: f64| opt(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
            let ids: Vec<u32> = match opt("ids") {
                Some(list) => list.split(',').filter_map(|v| v.trim().parse().ok()).collect(),
                None => g.tokenize(input),
            };
            let steps = opt("steps").and_then(|v| v.parse().ok()).unwrap_or_else(|| g.steps_for(num("seconds", 2.0) as f32));
            let o = modeldive_engine::musicgen::Options { steps, guidance: num("guidance", g.default_guidance as f64) as f32, sample: !flag("greedy"), top_k: num("top_k", g.default_top_k as f64) as usize, temperature: num("temperature", g.default_temperature as f64) as f32, seed: num("seed", 0.0) as u64 };
            // `prompt=clip.wav`: continue that clip (its EnCodec codes go in first).
            let prompt = match opt("prompt") {
                Some(p) => Some(g.prompt_codes(&modeldive_engine::audio::load_rate(std::path::Path::new(&p), g.codec.sampling_rate)?)),
                None => None,
            };
            let r = g.continue_audio(&ids, prompt.as_deref(), &o, |_| true)?;
            if let Some(d) = &dump {
                std::fs::write(d.join("waveform.f32"), bytes(&r.audio))?;
                std::fs::write(d.join("scores.f32"), bytes(&r.scores.concat()))?;
            }
            if let Some(path) = opt("out") {
                std::fs::write(path, modeldive_engine::vits::wav_bytes(&r.audio, r.sampling_rate))?;
            }
            let secs = r.audio.len() as f64 / r.sampling_rate as f64;
            obj! { "ids" => ids.clone(), "codes" => Json::Array(r.codes.iter().map(|c| Json::from(c.clone())).collect()), "samples" => r.audio.len(), "sample_rate" => r.sampling_rate as i64, "seconds_audio" => secs, "prompt_frames" => prompt.as_ref().and_then(|p| p.first()).map_or(0, Vec::len) }
        }
        AudioModel::SpeechT5(t) => {
            let speaker = match opt("speaker") {
                Some(p) => modeldive_engine::speecht5::load_speaker(std::path::Path::new(&p))?,
                None => t.default_speaker.clone().unwrap_or_default(),
            };
            let num = |k: &str, d: f64| opt(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
            let o = modeldive_engine::speecht5::Options { prenet_dropout: if flag("deterministic") { 0.0 } else { num("dropout", 0.5) as f32 }, seed: num("seed", 0.0) as u64, max_len_ratio: num("maxlenratio", 20.0) as f32, ..Default::default() };
            let ids: Option<Vec<u32>> = opt("ids").map(|l| l.split(',').filter_map(|v| v.trim().parse().ok()).collect());
            let r = match &ids {
                Some(ids) => t.synthesize(Err(ids), &speaker, &o, |_, _| true)?,
                None => t.synthesize(Ok(input), &speaker, &o, |_, _| true)?,
            };
            if let Some(d) = &dump {
                std::fs::write(d.join("mel.f32"), bytes(&r.mel))?;
                std::fs::write(d.join("waveform.f32"), bytes(&r.waveform))?;
            }
            if let Some(path) = opt("out") {
                std::fs::write(path, modeldive_engine::vits::wav_bytes(&r.waveform, r.sample_rate))?;
            }
            obj! { "ids" => r.ids.clone(), "frames" => r.frames, "samples" => r.waveform.len(), "sample_rate" => r.sample_rate as i64, "seconds_audio" => r.waveform.len() as f64 / r.sample_rate as f64, "vocoder" => t.vocoder.is_some() }
        }
        AudioModel::Clap(c) => {
            // 48 kHz WAVs are read as they are (no resampling); other rates are resampled.
            let wav = modeldive_engine::audio::load_rate(std::path::Path::new(input), c.sample_rate)?;
            let a = c.audio(&wav, |_, _| {})?;
            let template = opt("template").unwrap_or_else(|| "This is a sound of {}.".into());
            let labels: Vec<String> = opt("labels").map(|l| l.split('|').map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).collect()).unwrap_or_default();
            let texts: Vec<String> = opt("texts").map(|l| l.split('|').map(str::to_string).collect()).unwrap_or_default();
            let mut text_embeds = Vec::new();
            let mut text_ids = Vec::new();
            for t in &texts {
                let (e, ids) = c.text_embed(t)?;
                text_embeds.extend(e);
                text_ids.push(Json::from(ids));
            }
            if let Some(d) = &dump {
                std::fs::write(d.join("features.f32"), bytes(&a.features.data))?;
                std::fs::write(d.join("audio_embeds.f32"), bytes(&a.embedding))?;
                std::fs::write(d.join("text_embeds.f32"), bytes(&text_embeds))?;
            }
            let ranked = c.zero_shot(&a.embedding, &labels, &template)?;
            let mut order: Vec<usize> = (0..ranked.len()).collect();
            order.sort_by(|x, y| ranked[*y].2.total_cmp(&ranked[*x].2));
            let top: Vec<Json> = order.iter().map(|&i| obj! { "label" => ranked[i].0.clone(), "logit" => ranked[i].1 as f64, "p" => ranked[i].2 as f64 }).collect();
            let sims: Vec<Json> = texts.iter().enumerate().map(|(i, t)| obj! { "text" => t.clone(), "cosine" => modeldive_engine::clip::dot(&a.embedding, &text_embeds[i * c.embed_dim..(i + 1) * c.embed_dim]) as f64 }).collect();
            obj! { "top" => Json::Array(top), "texts" => Json::Array(sims), "text_ids" => Json::Array(text_ids), "frames" => a.features.frames, "channels" => a.features.channels, "cut" => a.features.cut, "embedding_size" => a.embedding.len(), "logit_scale" => c.logit_scale_a.exp() as f64, "seconds_audio" => wav.len() as f64 / c.sample_rate as f64 }
        }
        AudioModel::Encodec(e) => {
            let wav = modeldive_engine::audio::load_rate(std::path::Path::new(input), e.sampling_rate)?;
            let enc = e.encode(&wav, opt("codebooks").and_then(|v| v.parse().ok()));
            let audio = e.decode(&enc.codes, enc.scale);
            if let Some(path) = opt("out") {
                std::fs::write(path, modeldive_engine::vits::wav_bytes(&audio, e.sampling_rate))?;
            }
            let num: f64 = wav.iter().zip(&audio).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = wav.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().max(1e-12);
            extra = Some(obj! { "codes" => Json::Array(enc.codes.iter().map(|c| Json::from(c.clone())).collect()), "frames" => enc.codes.first().map_or(0, Vec::len), "snr_db" => 10.0 * (den / num.max(1e-12)).log10(), "sample_rate" => e.sampling_rate as i64 });
            Json::object()
        }
    };
    if let Some(j) = extra.take() {
        out = j;
    }
    let run = t1.elapsed().as_secs_f64();
    out.insert("arch", m.arch());
    out.insert("task", m.task());
    out.insert("seconds_loading", loaded);
    out.insert("seconds_run", run);
    if seconds > 0.0 {
        out.insert("seconds_audio", seconds);
        out.insert("real_time_factor", run / seconds);
    }
    Ok(out)
}
