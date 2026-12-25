//! CLI: `modeldive film`: the introduction film as a video file, and the tools for its narration.

use std::path::{Path, PathBuf};

use modeldive_core::{obj, Error, Json, Result};
use modeldive_studio::shell::film::{adpcm, export, narration, script};

const USAGE: &str = "usage: modeldive film --out FILE.mp4 [--size 1920x1080] [--lang en] [--theme dark|light] [--fps 60] [--no-captions] [--no-voice]";

pub fn run(args: &[String]) -> Result<Json> {
    let value = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let has = |k: &str| args.iter().any(|a| a == k);
    let number = |k: &str, d: f32| match value(k) {
        Some(v) => v.parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0).ok_or_else(|| Error::new(format!("{k} needs a number, not {v}"))),
        None => Ok(d),
    };
    if let Some(code) = value("--lang") {
        if !modeldive_studio::lang::LANGUAGES.iter().any(|l| l.code == code) {
            return Err(Error::new(format!("--lang: no language called {code}")));
        }
        modeldive_studio::lang::set(&code);
    }
    // The lines to record, in order.
    if has("--script") {
        return Ok(Json::Array(script::LINES.iter().enumerate().flat_map(|(i, l)| {
            let text = modeldive_studio::lang::tr(l.text);
            match script::six(&text).filter(|_| l.is_list()) {
                Some(parts) => parts.into_iter().enumerate().map(|(k, p)| (format!("{:02}-{}.wav", i + 1, k + 1), p)).collect(),
                None => vec![(format!("{:02}.wav", i + 1), text)],
            }
        }).map(|(file, text)| obj! { "file" => file, "text" => text }).collect()));
    }
    // Recordings as WAV files, turned into the small files that are built into the app.
    if let Some(from) = value("--voice-in") {
        let to = value("--voice-out").ok_or_else(|| Error::new("--voice-in FOLDER needs --voice-out FOLDER"))?;
        return convert(Path::new(&from), Path::new(&to));
    }
    let (width, height) = match value("--size") {
        Some(s) => s.split_once('x').and_then(|(w, h)| Some((w.parse::<usize>().ok()?, h.parse::<usize>().ok()?))).filter(|(w, h)| (160..=7680).contains(w) && (160..=7680).contains(h)).ok_or_else(|| Error::new("--size is WIDTHxHEIGHT in pixels, such as 1920x1080"))?,
        None => (1920, 1080),
    };
    let dark = match value("--theme").as_deref() {
        None | Some("dark") => true,
        Some("light") => false,
        Some(o) => return Err(Error::new(format!("--theme is dark or light, not {o}"))),
    };
    let options = export::Options {
        width,
        height,
        fps: (number("--fps", 60.0)? as usize).clamp(1, 120),
        dark,
        captions: !has("--no-captions"),
        system_voice: !has("--no-voice"),
        from: number("--from", 0.0)?,
        to: number("--to", 1e6)?,
    };
    // Small pictures of the whole film on one page, to look it over.
    if let Some(sheet) = value("--sheet") {
        let frames = export::sheet(Path::new(&sheet), &options, number("--every", 2.0)?.max(0.05), (number("--across", 5.0)? as usize).max(1), has("--bare")).map_err(Error::new)?;
        return Ok(obj! { "written" => sheet, "frames" => frames });
    }
    let out = PathBuf::from(value("--out").ok_or_else(|| Error::new(USAGE))?);
    let begin = std::time::Instant::now();
    let done = export::export(&out, &options).map_err(Error::new)?;
    let files: Vec<Json> = done.files.iter().map(|f| Json::from(f.display().to_string())).collect();
    let voice = match done.voice {
        narration::Voice::Recorded => "recorded",
        narration::Voice::System => "system",
        narration::Voice::None => "none",
    };
    Ok(obj! { "written" => Json::Array(files), "frames" => done.frames, "seconds" => done.seconds as f64, "voice" => voice, "took" => begin.elapsed().as_secs_f64() })
}

fn convert(from: &Path, to: &Path) -> Result<Json> {
    std::fs::create_dir_all(to)?;
    let mut rows = Vec::new();
    let mut total = 0;
    for (i, line) in script::LINES.iter().enumerate() {
        let load = |name: String| -> Result<adpcm::Clip> {
            let source = from.join(name);
            let clip = adpcm::read(&std::fs::read(&source).map_err(|e| Error::new(format!("{}: {e}", source.display())))?)?;
            let clip = narration::trim(adpcm::resample(&clip, 24_000));
            if clip.seconds() < 0.15 {
                return Err(Error::new(format!("{} is silent", source.display())));
            }
            Ok(clip)
        };
        // A list comes as one file for each of its six parts: 10-1.wav to 10-6.wav.
        let clip = if line.is_list() {
            narration::steps((1..=6).map(|k| load(format!("{:02}-{k}.wav", i + 1))).collect::<Result<Vec<_>>>()?)
        } else {
            load(format!("{:02}.wav", i + 1))?
        };
        let bytes = adpcm::encode(&clip);
        total += bytes.len();
        std::fs::write(to.join(format!("{:02}.adpcm", i + 1)), &bytes)?;
        // How long the scene lasts with this voice, to see that the two fit.
        let scene = (line.lead + clip.seconds() + line.tail).max(line.min);
        rows.push(obj! { "line" => i + 1, "seconds" => clip.seconds() as f64, "scene" => scene as f64, "bytes" => bytes.len() });
    }
    Ok(obj! { "clips" => Json::Array(rows), "bytes" => total })
}
